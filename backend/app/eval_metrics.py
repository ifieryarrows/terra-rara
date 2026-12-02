"""Shared econometric, probabilistic, and anti-overfitting evaluation metrics.

Pure ``numpy`` + ``scipy.stats`` primitives shared across TFT-ASRO weekly checks,
Quality Gate v2, and the Long-Term (20D/60D/120D) Outlook backtester.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable, Optional

import numpy as np
from scipy import stats


def newey_west_variance(x: np.ndarray, nlags: int = 1) -> float:
    """Bartlett-kernel HAC long-run variance estimator floored at 1e-12."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1e-12
    xc = arr - np.mean(arr)
    lrv = float(np.dot(xc, xc) / n)
    if n >= 3 and nlags > 0:
        for lag in range(1, min(int(nlags), n - 1) + 1):
            w = 1.0 - lag / (nlags + 1.0)
            cov = float(np.dot(xc[lag:], xc[:-lag]) / n)
            lrv += 2.0 * w * cov
    return max(float(lrv), 1e-12)


def crps_from_quantiles(
    y: np.ndarray,
    q_mat: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
) -> float:
    """Proper CRPS approximation via ``2 * mean`` pinball loss across quantile levels."""
    y_arr = np.asarray(y, dtype=np.float64)
    qm = np.asarray(q_mat, dtype=np.float64)
    qs = tuple(float(q) for q in quantiles)
    if len(y_arr) == 0 or qm.ndim != 2 or qm.shape[0] != len(y_arr) or qm.shape[1] != len(qs):
        return 0.0
    losses = []
    for idx_q, qv in enumerate(qs):
        err = y_arr - qm[:, idx_q]
        losses.append(float(np.mean(np.maximum(qv * err, (qv - 1.0) * err))))
    return float(2.0 * np.mean(losses))


def crps_skill(
    y: np.ndarray,
    q_mat: np.ndarray,
    q_ref: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
) -> float:
    """CRPS skill score vs. reference density (``1 - CRPS / CRPS_ref``)."""
    qs = tuple(float(q) for q in quantiles)
    c_mod = crps_from_quantiles(y, q_mat, qs)
    c_ref = crps_from_quantiles(y, q_ref, qs)
    if c_ref <= 1e-12:
        return 0.0
    return float(1.0 - (c_mod / c_ref))


def winkler_interval_score(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Proper central ``(1 - alpha)`` Winkler interval score (lower is sharper/better)."""
    y_arr = np.asarray(y, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if len(y_arr) == 0 or alpha <= 0.0 or alpha >= 1.0:
        return 0.0
    width = np.maximum(0.0, hi - lo)
    penalty = (2.0 / alpha) * (np.maximum(0.0, lo - y_arr) + np.maximum(0.0, y_arr - hi))
    return float(np.mean(width + penalty))


def winkler_skill(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    ref_lower: np.ndarray,
    ref_upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Winkler interval skill vs. reference envelope (``1 - Winkler / Winkler_ref``)."""
    w_mod = winkler_interval_score(y, lower, upper, alpha=alpha)
    w_ref = winkler_interval_score(y, ref_lower, ref_upper, alpha=alpha)
    if w_ref <= 1e-12:
        return 0.0
    return float(1.0 - (w_mod / w_ref))


def _christoffersen_lr_cc(chain: np.ndarray, alpha: float = 0.20) -> Optional[float]:
    """Single-chain Christoffersen (1998) LR_cc statistic, or None if chain is too short."""
    h = np.asarray(chain, dtype=np.int64).reshape(-1)
    n = len(h)
    if n < 15:
        return None
    p_target = max(min(1.0 - float(alpha), 1.0 - 1e-6), 1e-6)
    n1 = int(np.sum(h))
    n0 = n - n1
    p_hat = max(min(n1 / n, 1.0 - 1e-6), 1e-6)

    ll_0 = n1 * math.log(p_target) + n0 * math.log(1.0 - p_target)
    ll_1 = (n1 * math.log(p_hat) if n1 > 0 else 0.0) + (n0 * math.log(1.0 - p_hat) if n0 > 0 else 0.0)
    lr_uc = max(0.0, -2.0 * (ll_0 - ll_1))

    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))
    pi0 = max(min(n01 / max(n00 + n01, 1), 1.0 - 1e-6), 1e-6) if (n00 + n01) > 0 else p_hat
    pi1 = max(min(n11 / max(n10 + n11, 1), 1.0 - 1e-6), 1e-6) if (n10 + n11) > 0 else p_hat

    ll_ind0 = ((n00 + n10) * math.log(1.0 - p_hat)) + ((n01 + n11) * math.log(p_hat))
    ll_ind1 = (
        (n00 * math.log(1.0 - pi0) if n00 > 0 else 0.0)
        + (n01 * math.log(pi0) if n01 > 0 else 0.0)
        + (n10 * math.log(1.0 - pi1) if n10 > 0 else 0.0)
        + (n11 * math.log(pi1) if n11 > 0 else 0.0)
    )
    lr_ind = max(0.0, -2.0 * (ll_ind0 - ll_ind1))
    return float(lr_uc + lr_ind)


def christoffersen_cc_test(
    hits: np.ndarray,
    alpha: float = 0.20,
    *,
    step: int = 1,
) -> tuple[float, float]:
    """Christoffersen (1998) joint unconditional coverage & independence LR_cc test.

    When ``step > 1`` (overlapping multi-step forecasts), evaluates non-overlapping
    phase-shifted sub-chains ``hits[offset::step]`` and averages ``LR_cc`` so
    mechanical ``MA(step-1)`` serial overlap does not artificially force ``p -> 0``.
    """
    h = np.asarray(hits, dtype=np.int64).reshape(-1)
    step_i = max(1, int(step))
    if step_i <= 1:
        lr_cc = _christoffersen_lr_cc(h, alpha=alpha)
        if lr_cc is None:
            return 0.0, 1.0
        p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
        return lr_cc, p_cc

    lr_vals = [
        lr
        for offset in range(step_i)
        if (lr := _christoffersen_lr_cc(h[offset::step_i], alpha=alpha)) is not None
    ]
    if not lr_vals:
        return 0.0, 1.0
    lr_cc = float(np.mean(lr_vals))
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return lr_cc, p_cc


def clark_west_hac_test(
    y: np.ndarray,
    yhat_model: np.ndarray,
    yhat_bench: np.ndarray,
    nlags: int = 1,
) -> tuple[float, float]:
    """Clark-West (2007) HAC-adjusted MSPE test vs. nested benchmark."""
    y_arr = np.asarray(y, dtype=np.float64)
    ym = np.asarray(yhat_model, dtype=np.float64)
    y0 = np.asarray(yhat_bench, dtype=np.float64)
    n = len(y_arr)
    if n < 8:
        return 0.0, 1.0
    e0 = y_arr - y0
    em = y_arr - ym
    f_t = (e0 ** 2) - (em ** 2 - (ym - y0) ** 2)
    lrv = newey_west_variance(f_t, nlags=max(1, int(nlags)))
    stat = float(np.mean(f_t) / math.sqrt(lrv / n))
    p_val = float(1.0 - stats.norm.cdf(stat))
    return stat, p_val


def pesaran_timmermann_test(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann (1992) non-parametric directional timing test."""
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    n = len(y_arr)
    if n < 10:
        return 0.0, 1.0
    s_y = (y_arr > 0.0).astype(np.float64)
    s_f = (yh_arr > 0.0).astype(np.float64)
    p_y = float(np.mean(s_y))
    p_f = float(np.mean(s_f))
    p_hat = float(np.mean(s_y == s_f))
    p_star = p_y * p_f + (1.0 - p_y) * (1.0 - p_f)
    if p_star <= 1e-6 or p_star >= 1.0 - 1e-6:
        return 0.0, 1.0
    v_p = (p_star * (1.0 - p_star)) / n
    v_star = (
        (((2.0 * p_y - 1.0) ** 2) * p_f * (1.0 - p_f)) / n
        + (((2.0 * p_f - 1.0) ** 2) * p_y * (1.0 - p_y)) / n
        + (4.0 * p_y * p_f * (1.0 - p_y) * (1.0 - p_f)) / (n ** 2)
    )
    denom = v_p - v_star
    if denom <= 1e-12:
        return 0.0, 1.0
    stat = float((p_hat - p_star) / math.sqrt(denom))
    p_val = float(1.0 - stats.norm.cdf(stat))
    return stat, p_val


def mincer_zarnowitz_diagnostics(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float, float]:
    """OLS ``y = alpha + beta * yhat + eps`` returning ``(alpha, beta, r2)``."""
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    if len(y_arr) < 3 or float(np.std(yh_arr)) <= 1e-9:
        mean_y = float(np.mean(y_arr)) if len(y_arr) else 0.0
        return mean_y, 0.0, 0.0
    slope, intercept, r_val, _, _ = stats.linregress(yh_arr, y_arr)
    return float(intercept), float(slope), float(r_val ** 2)


def balanced_directional_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    """Average of positive-regime recall and non-positive-regime recall."""
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    if len(y_arr) == 0:
        return 0.5
    up_mask = y_arr > 0.0
    dn_mask = y_arr <= 0.0
    up_acc = float(np.mean(yh_arr[up_mask] > 0.0)) if np.any(up_mask) else 0.5
    dn_acc = float(np.mean(yh_arr[dn_mask] <= 0.0)) if np.any(dn_mask) else 0.5
    return float(0.5 * (up_acc + dn_acc))


def vol_sized_portfolio_returns(
    y: np.ndarray,
    yhat: np.ndarray,
    scale: np.ndarray,
    cost_bps: float = 10.0,
) -> np.ndarray:
    """Continuous vol-scaled strategy returns net of proportional turnover costs."""
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    sc_arr = np.maximum(np.asarray(scale, dtype=np.float64), 1e-4)
    if len(y_arr) == 0:
        return np.empty(0, dtype=np.float64)
    w = np.clip(yh_arr / sc_arr, -1.0, 1.0)
    dw = np.abs(np.diff(w, prepend=0.0))
    cost = (float(cost_bps) / 10000.0) * dw
    return w * y_arr - cost


def certainty_equivalent_return_bps(
    port_returns: np.ndarray,
    annualisation: float,
    nlags: int = 1,
    gamma: float = 3.0,
) -> float:
    """Annualized Certainty Equivalent Return in bps (``E[r] - 0.5 * gamma * Var``).

    ``port_returns`` contains horizon-matched returns whose single-period variance
    scales linearly with ``annualisation`` without inflating mechanical overlap
    autocorrelation. ``nlags`` is retained for signature compatibility.
    """
    _ = nlags
    pr = np.asarray(port_returns, dtype=np.float64)
    pr = pr[np.isfinite(pr)]
    if len(pr) < 2:
        return 0.0
    period_var = max(float(np.var(pr, ddof=1)), 0.0)
    ann_mean = float(np.mean(pr) * float(annualisation))
    ann_var = float(period_var * float(annualisation))
    return float((ann_mean - 0.5 * float(gamma) * ann_var) * 10000.0)


def deflated_sharpe_ratio(
    sr_obs: float,
    returns: np.ndarray,
    n_trials: int,
    annualisation: float,
    effective_n: int,
) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio accounting for skew/kurtosis/trials."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n_eff = max(int(effective_n), 4)
    if n_trials <= 1 or len(r) < 4 or float(np.std(r)) < 1e-12:
        return 0.5
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    sr_per = float(sr_obs) / math.sqrt(max(float(annualisation), 1.0))
    euler_gamma = 0.5772156649
    sr_zero = math.sqrt(1.0 / max(n_eff, 2)) * (
        (1.0 - euler_gamma) * stats.norm.ppf(1.0 - 1.0 / n_trials)
        + euler_gamma * stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    denom_sq = max(1.0 - skew * sr_per + ((kurt - 1.0) / 4.0) * (sr_per ** 2), 1e-6)
    z = (sr_per - sr_zero) * math.sqrt(n_eff - 1.0) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting."""
    mat_in = np.asarray(returns_matrix, dtype=np.float64)
    if mat_in.ndim != 2:
        return float("nan")
    t_len, n_models = mat_in.shape
    if n_blocks < 4 or (n_blocks % 2) != 0 or t_len < n_blocks * 4 or n_models < 3:
        return float("nan")
    trim = (t_len // n_blocks) * n_blocks
    mat = mat_in[:trim]
    blocks = np.array_split(mat, n_blocks, axis=0)
    half = n_blocks // 2
    under_median = 0
    total = 0
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = [i for i in range(n_blocks) if i not in is_idx]
        is_r = np.concatenate([blocks[i] for i in is_idx], axis=0)
        oos_r = np.concatenate([blocks[i] for i in oos_idx], axis=0)
        is_sr = np.mean(is_r, axis=0) / np.maximum(np.std(is_r, axis=0), 1e-8)
        oos_sr = np.mean(oos_r, axis=0) / np.maximum(np.std(oos_r, axis=0), 1e-8)
        best_m = int(np.argmax(is_sr))
        rank = float(np.mean(oos_sr <= oos_sr[best_m]))
        if rank < 0.5:
            under_median += 1
        total += 1
    return float(under_median / max(total, 1))


def lins_concordance_correlation(y: np.ndarray, pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient penalizing variance shrinkage & bias."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return 0.0
    yf = y_arr[mask]
    pf = p_arr[mask]
    my = float(np.mean(yf))
    mp = float(np.mean(pf))
    vy = float(np.var(yf))
    vp = float(np.var(pf))
    cov = float(np.mean((yf - my) * (pf - mp)))
    denom = vy + vp + (my - mp) ** 2
    return float((2.0 * cov) / denom) if denom > 1e-12 else 0.0


def high_conviction_directional_accuracy(
    y: np.ndarray,
    pred: np.ndarray,
    top_quantile: float = 0.40,
) -> float:
    """Directional accuracy over top ``top_quantile`` non-zero prediction magnitudes."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return 0.5
    yf = y_arr[mask]
    pf = p_arr[mask]
    abs_p = np.abs(pf)
    q = float(np.clip(top_quantile, 0.05, 1.0))
    thr = float(np.quantile(abs_p, 1.0 - q))
    top_mask = abs_p >= max(thr, 1e-9)
    if int(np.sum(top_mask)) < 5:
        return float(np.mean(np.sign(yf) == np.sign(pf)))
    return float(np.mean(np.sign(yf[top_mask]) == np.sign(pf[top_mask])))


_HORIZON_MAGNITUDE_BOUNDS: dict[str, tuple[float, float]] = {
    "20D": (1.5, 4.0),
    "60D": (2.5, 7.0),
    "120D": (4.0, 10.0),
}


def magnitude_aware_hit_metrics(
    y_log: np.ndarray,
    pred_log: np.ndarray,
    horizon_key: str,
) -> dict[str, float]:
    """Compute magnitude-aware hit rates and tiny-prediction benchmaxxing rate in simple-% space."""
    y_arr = np.asarray(y_log, dtype=np.float64)
    p_arr = np.asarray(pred_log, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return {
            "real_hit_40": 0.0,
            "big_real_hit_40": 0.0,
            "tiny_false_hit_rate": 0.0,
            "r2_zero": 0.0,
        }

    y_pct = (np.exp(np.clip(y_arr[mask], -2.0, 2.0)) - 1.0) * 100.0
    p_pct = (np.exp(np.clip(p_arr[mask], -2.0, 2.0)) - 1.0) * 100.0
    abs_y = np.abs(y_pct)
    abs_p = np.abs(p_pct)
    same_sign = np.sign(y_pct) == np.sign(p_pct)
    min_floor, big_thr = _HORIZON_MAGNITUDE_BOUNDS.get(horizon_key, (2.5, 7.0))

    meaningful = abs_y >= min_floor
    if np.any(meaningful):
        rh40 = float(
            np.mean(
                same_sign[meaningful]
                & (abs_p[meaningful] >= 0.40 * abs_y[meaningful])
                & (abs_p[meaningful] <= 2.00 * abs_y[meaningful])
            )
        )
    else:
        rh40 = float(np.mean(np.abs(p_pct - y_pct) <= min_floor))

    big_mask = abs_y >= big_thr
    if np.any(big_mask):
        big_rh40 = float(
            np.mean(
                same_sign[big_mask]
                & (abs_p[big_mask] >= 0.40 * abs_y[big_mask])
                & (abs_p[big_mask] <= 2.00 * abs_y[big_mask])
            )
        )
        tiny_false = float(
            np.mean(same_sign[big_mask] & (abs_p[big_mask] < 0.25 * abs_y[big_mask]))
        )
    else:
        big_rh40 = rh40
        tiny_false = 0.0

    den = float(np.sum(y_pct ** 2))
    r2_zero = float(1.0 - np.sum((y_pct - p_pct) ** 2) / den) if den > 1e-12 else 0.0
    return {
        "real_hit_40": round(rh40, 4),
        "big_real_hit_40": round(big_rh40, 4),
        "tiny_false_hit_rate": round(tiny_false, 4),
        "r2_zero": round(r2_zero, 4),
    }


def scenario_active_metrics(
    y_log: np.ndarray,
    pred_log: np.ndarray,
    q25_log: np.ndarray,
    q75_log: np.ndarray,
    consensus: np.ndarray,
    horizon_key: str,
    min_consensus: float = 0.65,
) -> dict[str, float]:
    """Evaluate Option-2 active scenario targets (0.5*(p50 + Q75/Q25)) on high-consensus calls."""
    y_arr = np.asarray(y_log, dtype=np.float64)
    p_arr = np.asarray(pred_log, dtype=np.float64)
    q25_arr = np.asarray(q25_log, dtype=np.float64)
    q75_arr = np.asarray(q75_log, dtype=np.float64)
    cons_arr = np.asarray(consensus, dtype=np.float64)
    mask = (
        np.isfinite(y_arr)
        & np.isfinite(p_arr)
        & np.isfinite(q25_arr)
        & np.isfinite(q75_arr)
        & np.isfinite(cons_arr)
    )
    if int(np.sum(mask)) < 3:
        return {
            "active_da": 0.5,
            "active_coverage": 0.0,
            "scenario_mid_rh40": 0.0,
            "scenario_profit_factor": 1.0,
            "scenario_expectancy_pct": 0.0,
        }

    act = mask & (cons_arr >= float(min_consensus))
    cov = float(np.mean(cons_arr[mask] >= float(min_consensus)))
    if int(np.sum(act)) < 5:
        return {
            "active_da": 0.5,
            "active_coverage": round(cov, 4),
            "scenario_mid_rh40": 0.0,
            "scenario_profit_factor": 1.0,
            "scenario_expectancy_pct": 0.0,
        }

    y_pct = (np.exp(np.clip(y_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    p_pct = (np.exp(np.clip(p_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    q25_pct = (np.exp(np.clip(q25_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    q75_pct = (np.exp(np.clip(q75_arr[act], -2.0, 2.0)) - 1.0) * 100.0

    sgn = np.where(p_pct >= 0.0, 1.0, -1.0)
    scen_tgt = np.where(sgn >= 0.0, q75_pct, q25_pct)
    mid_tgt = 0.5 * (p_pct + scen_tgt)
    dir_ok = np.sign(y_pct) == sgn

    min_floor, _ = _HORIZON_MAGNITUDE_BOUNDS.get(horizon_key, (2.5, 7.0))
    mm = np.abs(y_pct) >= min_floor
    if np.any(mm):
        scen_rh40 = float(
            np.mean(
                dir_ok[mm]
                & (np.abs(mid_tgt[mm]) >= 0.40 * np.abs(y_pct[mm]))
                & (np.abs(mid_tgt[mm]) <= 2.00 * np.abs(y_pct[mm]))
            )
        )
    else:
        scen_rh40 = float(np.mean(np.abs(mid_tgt - y_pct) <= min_floor))

    signed_ret = sgn * y_pct
    wins = float(np.sum(signed_ret[signed_ret > 0.0]))
    losses = float(np.abs(np.sum(signed_ret[signed_ret < 0.0])))
    pf = float(wins / losses) if losses > 1e-6 else (2.0 if wins > 0.0 else 1.0)

    return {
        "active_da": round(float(np.mean(dir_ok)), 4),
        "active_coverage": round(cov, 4),
        "scenario_mid_rh40": round(scen_rh40, 4),
        "scenario_profit_factor": round(pf, 4),
        "scenario_expectancy_pct": round(float(np.mean(signed_ret)), 4),
    }
