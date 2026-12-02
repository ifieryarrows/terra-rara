"""Purged, horizon-matched expanding-origin walk-forward validation (20D / 60D / 120D)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from app.eval_metrics import (
    balanced_directional_accuracy,
    certainty_equivalent_return_bps,
    christoffersen_cc_test,
    clark_west_hac_test,
    crps_skill,
    deflated_sharpe_ratio,
    high_conviction_directional_accuracy,
    lins_concordance_correlation,
    magnitude_aware_hit_metrics,
    mincer_zarnowitz_diagnostics,
    pesaran_timmermann_test,
    scenario_active_metrics,
    vol_sized_portfolio_returns,
    winkler_skill,
)
from app.quality_gate import evaluate_long_term_quality_gate
from long_term.model import (
    DEFAULT_PARAMS,
    HORIZONS,
    QUANTILE_LEVELS,
    HorizonFrame,
    HorizonSpec,
    LongTermModelParams,
    ThetaComponents,
    _quantiles_to_3class_proba,
    apply_gated_split_cqr,
    blend_regime_proba,
    build_horizon_frame,
    compute_causal_shrinkage_alpha,
    compute_theta_components,
    fit_causal_proba_calibration,
    fit_ensemble,
    predict_ensemble,
    regime_classes,
    select_candidate_feature_universe,
    select_model_features,
)
from long_term.schemas import LongTermFoldMetrics, LongTermValidationSummary


@dataclass
class WalkForwardHorizonResult:
    summary: LongTermValidationSummary
    oof_abs_norm_residuals: np.ndarray
    oof_shrinkage_alpha: float = 1.00
    oof_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    oof_cqr_score: float = 0.0
    oof_cqr_applied: bool = False
    oof_proba_loc_scale: float = 0.60
    oof_proba_sigma_scale: float = 0.88


# ---------------------------------------------------------------------------
# Splits & metrics
# ---------------------------------------------------------------------------


def purged_walk_forward_splits(
    valid_positions: np.ndarray,
    horizon_weeks: int,
    *,
    n_folds: int = 5,
    min_train: int = 156,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-origin folds with a strict purge gap of ``horizon_weeks``."""
    valid = np.sort(np.asarray(valid_positions, dtype=int))
    if valid.size <= min_train + n_folds:
        return []
    test_pool = valid[min_train:]
    chunks = [c for c in np.array_split(test_pool, n_folds) if c.size]
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for te in chunks:
        tr = valid[valid <= te[0] - horizon_weeks]
        if tr.size:
            splits.append((tr, te))
    return splits


def sharpe_hac(returns: np.ndarray, annualisation: float, max_lag: int) -> float:
    """Newey-West (Bartlett) autocorrelation-adjusted annualized Sharpe ratio."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 3:
        return 0.0
    mu = r.mean()
    d = r - mu
    lrv = float(d @ d) / n
    for lag in range(1, min(max_lag, n - 1) + 1):
        lrv += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(d[lag:] @ d[:-lag]) / n
    if lrv <= 1e-18:
        return 0.0
    return float(math.sqrt(annualisation) * mu / math.sqrt(lrv))


def simple_sharpe(returns: np.ndarray, annualisation: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 3:
        return 0.0
    sd = r.std()
    return float(math.sqrt(annualisation) * r.mean() / sd) if sd > 1e-12 else 0.0


def directional_accuracy(actual: np.ndarray, pred: np.ndarray) -> float:
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if a.size == 0:
        return 0.0
    return float(np.mean(np.sign(a) == np.sign(p)))


def pinball_loss(actual: np.ndarray, quantiles: np.ndarray, levels: Iterable[float] = QUANTILE_LEVELS) -> float:
    a = np.asarray(actual, dtype=np.float64)[:, None]
    q = np.asarray(quantiles, dtype=np.float64)
    tau = np.asarray(list(levels), dtype=np.float64)[None, :]
    diff = a - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def quantile_crossing_rate(quantiles: np.ndarray, eps: float = 1e-12) -> float:
    q = np.asarray(quantiles, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 2 or q.shape[0] == 0:
        return 0.0
    return float(np.mean(np.diff(q, axis=1) < -eps))


def brier_multiclass(proba: np.ndarray, classes: np.ndarray) -> float:
    p = np.asarray(proba, dtype=np.float64)
    if p.size == 0:
        return 0.0
    onehot = np.eye(p.shape[1])[np.asarray(classes, dtype=int)]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def _coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    if len(actual) == 0:
        return 0.0
    return float(np.mean((actual >= lo) & (actual <= hi)))


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 1e-12 else 1.0


def _non_overlapping(n: int, horizon_weeks: int) -> np.ndarray:
    return np.arange(0, n, max(1, horizon_weeks))


def _fmt_date(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _apply_causal_oof_calibration(
    oof: pd.DataFrame,
    horizon_weeks: int,
    params: LongTermModelParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, bool, np.ndarray, float, float]:
    """Apply strictly causal expanding OOF shrinkage, overlap-aware Gated Split-CQR, and 3-class calibration."""
    n = len(oof)
    pos = oof["pos"].to_numpy(dtype=int)
    y = oof["y"].to_numpy(dtype=np.float64)
    raw = oof["pred_raw"].to_numpy(dtype=np.float64)
    q_raw = oof[["raw_q10", "raw_q25", "raw_q50", "raw_q75", "raw_q90"]].to_numpy(dtype=np.float64)
    sigma_h = oof["sigma_h"].to_numpy(dtype=np.float64)

    alphas = np.full(n, params.default_shrinkage_alpha, dtype=np.float64)
    pred_cal = np.empty(n, dtype=np.float64)
    q_shifted = np.empty((n, 5), dtype=np.float64)
    q_arr = np.empty((n, 5), dtype=np.float64)
    p_qcal = np.empty((n, 3), dtype=np.float64)
    train_ss_col = (
        oof["train_sigma_scale"].to_numpy(dtype=np.float64)
        if "train_sigma_scale" in oof.columns
        else np.full(n, 0.88, dtype=np.float64)
    )
    cached_ls = 0.60
    cached_ss = float(train_ss_col[0]) if n > 0 and np.isfinite(train_ss_col[0]) else 0.88
    last_fit_end = -1
    eff_min_proba = max(26, 4 * max(int(horizon_weeks), 1))

    for t in range(n):
        resolved_end = int(np.searchsorted(pos[:t], pos[t] - horizon_weeks, side="right"))
        if params.enable_shrinkage and resolved_end >= 26:
            alphas[t] = compute_causal_shrinkage_alpha(
                y[:resolved_end],
                raw[:resolved_end],
                horizon_weeks,
                prior_blocks=params.shrinkage_prior_blocks,
                min_alpha=params.min_shrinkage_alpha,
                default_alpha=params.default_shrinkage_alpha,
                max_alpha=params.max_shrinkage_alpha,
                target_magnitude_ratio=params.target_magnitude_ratio,
            )
        elif not params.enable_shrinkage:
            alphas[t] = 1.0
        pred_cal[t] = alphas[t] * raw[t]
        q_t = np.sort(q_raw[t] + (pred_cal[t] - raw[t]))
        q_shifted[t] = q_t

        q_cqr, _, _ = apply_gated_split_cqr(
            q_t.reshape(1, 5),
            np.array([sigma_h[t]]),
            y[:resolved_end] if resolved_end >= 20 else None,
            q_shifted[:resolved_end] if resolved_end >= 20 else None,
            sigma_h[:resolved_end] if resolved_end >= 20 else None,
            overlap_weeks=horizon_weeks,
        )
        q_arr[t] = q_cqr[0]
        pred_cal[t] = float(q_arr[t, 2])

        tr_ss_t = float(train_ss_col[t]) if np.isfinite(train_ss_col[t]) else 0.88
        if resolved_end >= eff_min_proba and (last_fit_end < 0 or resolved_end - last_fit_end >= 4):
            cached_ls, cached_ss = fit_causal_proba_calibration(
                y[:resolved_end],
                q_arr[:resolved_end],
                sigma_h[:resolved_end],
                params.regime_k,
                horizon_weeks=horizon_weeks,
                default_sigma_scale=tr_ss_t,
            )
            last_fit_end = resolved_end
        elif resolved_end < eff_min_proba:
            cached_ls = 0.60
            cached_ss = tr_ss_t
        p_qcal[t] = _quantiles_to_3class_proba(
            q_arr[t : t + 1],
            sigma_h[t : t + 1],
            params.regime_k,
            loc_scale=cached_ls,
            sigma_scale=cached_ss,
        )[0]

    final_alpha = (
        compute_causal_shrinkage_alpha(
            y,
            raw,
            horizon_weeks,
            prior_blocks=params.shrinkage_prior_blocks,
            min_alpha=params.min_shrinkage_alpha,
            default_alpha=params.default_shrinkage_alpha,
            max_alpha=params.max_shrinkage_alpha,
            target_magnitude_ratio=params.target_magnitude_ratio,
        )
        if params.enable_shrinkage
        else 1.0
    )
    q_all_shifted = np.sort(q_raw + (final_alpha * raw - raw)[:, None], axis=1)
    _, live_cqr_applied, live_cqr_score = apply_gated_split_cqr(
        q_all_shifted[-1:],
        sigma_h[-1:],
        y,
        q_all_shifted,
        sigma_h,
        overlap_weeks=horizon_weeks,
    )
    final_tr_ss = float(train_ss_col[-1]) if n > 0 and np.isfinite(train_ss_col[-1]) else 0.88
    final_ls, final_ss = fit_causal_proba_calibration(
        y,
        q_arr,
        sigma_h,
        params.regime_k,
        horizon_weeks=horizon_weeks,
        default_sigma_scale=final_tr_ss,
    )
    return (
        pred_cal,
        q_arr,
        alphas,
        final_alpha,
        live_cqr_score,
        live_cqr_applied,
        p_qcal,
        final_ls,
        final_ss,
    )


# ---------------------------------------------------------------------------
# Walk-forward driver
# ---------------------------------------------------------------------------


def run_horizon_walk_forward(
    frame: HorizonFrame,
    theta: ThetaComponents,
    *,
    params: LongTermModelParams = DEFAULT_PARAMS,
    n_folds: int = 10,
    min_train_weeks: Optional[int] = None,
) -> Optional[WalkForwardHorizonResult]:
    spec: HorizonSpec = frame.spec
    H = spec.weeks
    valid = np.where(frame.trainable)[0]
    min_train = (
        int(min_train_weeks)
        if min_train_weeks is not None
        else int(max(params.min_train_rows + H, min(312, valid.size // 2)))
    )
    splits = purged_walk_forward_splits(valid, H, n_folds=n_folds, min_train=min_train)
    if not splits:
        return None

    records: list[pd.DataFrame] = []
    fold_ranges: list[tuple[int, np.ndarray, np.ndarray]] = []

    for fold_idx, (tr, te) in enumerate(splits):
        if tr.size < params.min_train_rows:
            continue
        fit = fit_ensemble(frame, tr, theta, params, compute_inner_conformal=(fold_idx == 0))
        pred = predict_ensemble(fit, frame, te, theta, params, apply_shrinkage=False)
        y = frame.y[te]
        s = frame.sigma_h[te]
        cls = regime_classes(y, s, params.regime_k)
        emp_window = frame.y[tr[-params.ridge_window :]]
        emp_q = np.quantile(emp_window, QUANTILE_LEVELS)
        prior = np.bincount(regime_classes(frame.y[tr], frame.sigma_h[tr], params.regime_k), minlength=3)
        prior = (prior + 1.0) / (prior.sum() + 3.0)

        q_mat_raw = pred.raw_quantiles if pred.raw_quantiles is not None else pred.quantiles
        if fit.tabm_prep is not None and fit.tabm_prep.selected_indices is not None:
            X_f0_te = frame.X[te][:, fit.tabm_prep.selected_indices] if fit.tabm_prep.selected_indices else frame.X[te][:, :0]
        else:
            X_f0_te = frame.X[te]
        p_logit_te = fit.regime.predict_proba(X_f0_te)
        cons_arr = (
            pred.consensus_agreement
            if pred.consensus_agreement is not None
            else np.ones(len(te), dtype=np.float64)
        )
        df = pd.DataFrame(
            {
                "pos": te,
                "date": frame.index[te],
                "fold": fold_idx,
                "y": y,
                "sigma_h": s,
                "pred_raw": pred.raw_median,
                "pred_ridge": pred.ridge,
                "pred_theta": pred.theta,
                "consensus_agreement": cons_arr,
                "raw_q10": q_mat_raw[:, 0],
                "raw_q25": q_mat_raw[:, 1],
                "raw_q50": q_mat_raw[:, 2],
                "raw_q75": q_mat_raw[:, 3],
                "raw_q90": q_mat_raw[:, 4],
                "logit_bear": p_logit_te[:, 0],
                "logit_neut": p_logit_te[:, 1],
                "logit_bull": p_logit_te[:, 2],
                "p_bear": pred.proba[:, 0],
                "p_neut": pred.proba[:, 1],
                "p_bull": pred.proba[:, 2],
                "cls": cls,
                "prior_bear": prior[0],
                "prior_neut": prior[1],
                "prior_bull": prior[2],
                "train_sigma_scale": float(fit.proba_sigma_scale),
            }
        )
        for j, lvl in enumerate(QUANTILE_LEVELS):
            df[f"emp_q{int(lvl * 100)}"] = emp_q[j]
        records.append(df)
        fold_ranges.append((fold_idx, tr, te))

    if not records:
        return None

    oof = pd.concat(records, ignore_index=True).sort_values("pos").reset_index(drop=True)
    (
        p,
        q_arr,
        alphas,
        final_alpha,
        live_cqr_score,
        live_cqr_applied,
        p_qcal,
        final_proba_ls,
        final_proba_ss,
    ) = _apply_causal_oof_calibration(oof, H, params)

    oof["pred"] = p
    oof["shrinkage_alpha"] = alphas
    oof["q10"] = q_arr[:, 0]
    oof["q25"] = q_arr[:, 1]
    oof["q50"] = q_arr[:, 2]
    oof["q75"] = q_arr[:, 3]
    oof["q90"] = q_arr[:, 4]
    p_logit_oof = oof[["logit_bear", "logit_neut", "logit_bull"]].to_numpy(dtype=np.float64)
    proba_cal = blend_regime_proba(p_logit_oof, p_qcal, params.logit_weight)
    oof["p_bear"] = proba_cal[:, 0]
    oof["p_neut"] = proba_cal[:, 1]
    oof["p_bull"] = proba_cal[:, 2]

    folds: list[LongTermFoldMetrics] = []
    for fold_idx, tr, te in fold_ranges:
        sub = oof.loc[oof["fold"] == fold_idx]
        if sub.empty:
            continue
        yf = sub["y"].to_numpy()
        pf = sub["pred"].to_numpy()
        ptf = sub["pred_theta"].to_numpy()
        qf = sub[["q10", "q25", "q50", "q75", "q90"]].to_numpy()
        probf = sub[["p_bear", "p_neut", "p_bull"]].to_numpy()
        clsf = sub["cls"].to_numpy(dtype=int)
        no = _non_overlapping(len(sub), H)
        strat_f = np.sign(pf) * yf
        folds.append(
            LongTermFoldMetrics(
                fold_index=fold_idx,
                train_start=_fmt_date(frame.index[tr[0]]),
                train_end=_fmt_date(frame.index[tr[-1]]),
                test_start=_fmt_date(frame.index[te[0]]),
                test_end=_fmt_date(frame.index[te[-1]]),
                n_train=int(tr.size),
                n_test=int(te.size),
                n_non_overlapping=int(no.size),
                directional_accuracy=round(directional_accuracy(yf, pf), 4),
                non_overlapping_da=round(directional_accuracy(yf[no], pf[no]), 4),
                mae_vs_naive_zero=round(_safe_ratio(np.mean(np.abs(yf - pf)), np.mean(np.abs(yf))), 4),
                mae_vs_theta=round(_safe_ratio(np.mean(np.abs(yf - pf)), np.mean(np.abs(yf - ptf))), 4),
                sharpe_ratio=round(sharpe_hac(strat_f, spec.annualisation, H - 1), 4),
                pi80_coverage=round(_coverage(yf, qf[:, 0], qf[:, 4]), 4),
                brier_score=round(brier_multiclass(probf, clsf), 4),
            )
        )

    y = oof["y"].to_numpy()
    p_theta = oof["pred_theta"].to_numpy()
    emp_arr = oof[[f"emp_q{int(l * 100)}" for l in QUANTILE_LEVELS]].to_numpy()
    proba = oof[["p_bear", "p_neut", "p_bull"]].to_numpy()
    prior = oof[["prior_bear", "prior_neut", "prior_bull"]].to_numpy()
    cls = oof["cls"].to_numpy(dtype=int)
    no = _non_overlapping(len(oof), H)
    strat = np.sign(p) * y

    mae = float(np.mean(np.abs(y - p)))
    pinball_model = pinball_loss(y, q_arr)
    pinball_emp = pinball_loss(y, emp_arr)

    sigma_h_arr = oof["sigma_h"].to_numpy()
    pos_w = np.clip(p / np.maximum(sigma_h_arr, 1e-4), -1.0, 1.0)
    sized_sharpe = sharpe_hac(pos_w * y, spec.annualisation, H - 1)
    mag_ratio = _safe_ratio(float(np.mean(np.abs(p))), float(np.mean(np.abs(y))))
    pearson_r = (
        float(np.corrcoef(y, p)[0, 1])
        if np.std(p) > 1e-9 and np.std(y) > 1e-9
        else 0.0
    )
    madl_skill = float(np.mean(np.sign(p) * y) / max(float(np.mean(np.abs(y))), 1e-8))
    da_all = directional_accuracy(y, p)
    da_no = directional_accuracy(y[no], p[no])
    da_mean = 0.5 * (da_all + da_no)
    dir_component = (
        0.5 * float(np.clip((da_mean - 0.45) / 0.15, 0.0, 1.0))
        + 0.5 * float(np.clip((sized_sharpe + 0.20) / 0.80, 0.0, 1.0))
    )
    amp_match = max(0.0, 1.0 - abs(mag_ratio - 0.55) / 0.55)
    corr_component = float(np.clip((pearson_r + 0.05) / 0.35, 0.0, 1.0))
    mag_component = 0.5 * amp_match + 0.5 * corr_component
    dir_mag_score = 0.5 * dir_component + 0.5 * mag_component

    # Proper probabilistic, econometric & utility diagnostics against causal Zero-RW density
    z_q = np.array([stats.norm.ppf(qv) for qv in QUANTILE_LEVELS], dtype=np.float64)
    q_zero = np.outer(np.maximum(sigma_h_arr, 1e-4), z_q)
    zero_ref = np.zeros_like(y, dtype=np.float64)
    crps_sk = crps_skill(y, q_arr, q_zero, QUANTILE_LEVELS)
    wink_sk = winkler_skill(y, q_arr[:, 0], q_arr[:, 4], q_zero[:, 0], q_zero[:, 4], alpha=0.20)
    hits_80 = (y >= q_arr[:, 0]) & (y <= q_arr[:, 4])
    _, cc_p = christoffersen_cc_test(hits_80, alpha=0.20, step=max(1, int(H)))
    _, mz_b, _ = mincer_zarnowitz_diagnostics(y, p)
    _, pt_p = pesaran_timmermann_test(y, p)
    _, cw_p = clark_west_hac_test(y, p, zero_ref, nlags=max(1, H))
    bal_da = balanced_directional_accuracy(y, p)
    port_r = vol_sized_portfolio_returns(y, p, sigma_h_arr, cost_bps=10.0)
    dcer_bps = certainty_equivalent_return_bps(port_r, spec.annualisation, nlags=max(1, H))
    dsr_val = deflated_sharpe_ratio(
        sized_sharpe, port_r, n_trials=12, annualisation=spec.annualisation, effective_n=max(int(no.size), 6)
    )
    ccc_val = lins_concordance_correlation(y, p)
    hi_conv_da = high_conviction_directional_accuracy(y, p, top_quantile=0.40)
    cons_arr = oof["consensus_agreement"].to_numpy(dtype=np.float64)
    cons_thr = params.effective_consensus_min_agreement(H)
    cons_mask = cons_arr >= cons_thr
    cons_active_cov = float(np.mean(cons_mask)) if cons_mask.size else 0.0
    cons_active_da = (
        directional_accuracy(y[cons_mask], p[cons_mask])
        if int(np.sum(cons_mask)) >= 5
        else da_all
    )
    mag_metrics = magnitude_aware_hit_metrics(y, p, spec.key)
    scen_metrics = scenario_active_metrics(
        y,
        p,
        q_arr[:, 1],
        q_arr[:, 3],
        cons_arr,
        spec.key,
        min_consensus=cons_thr,
    )

    q_cross_rate = round(quantile_crossing_rate(q_arr), 6)
    pi80_cov = round(_coverage(y, q_arr[:, 0], q_arr[:, 4]), 4)
    mae_zero = round(_safe_ratio(mae, float(np.mean(np.abs(y)))), 4)
    sharpe_unadjusted = round(sharpe_hac(strat, spec.annualisation, H - 1), 4)
    brier_model = round(brier_multiclass(proba, cls), 4)
    brier_prior = round(brier_multiclass(prior, cls), 4)

    gate_report = evaluate_long_term_quality_gate(
        {
            "n_samples": int(len(oof)),
            "n_purged_oos_samples": int(len(oof)),
            "directional_accuracy": round(da_all, 4),
            "mae_vs_naive_zero": mae_zero,
            "pi80_coverage": pi80_cov,
            "brier_score": brier_model,
            "brier_score_prior_baseline": brier_prior,
            "sharpe_ratio": sharpe_unadjusted,
            "sized_sharpe_ratio": round(sized_sharpe, 4),
            "magnitude_ratio": round(mag_ratio, 4),
            "quantile_crossing_rate": q_cross_rate,
            "crps_skill": round(crps_sk, 4),
            "winkler_skill": round(wink_sk, 4),
            "cc_p_value": round(cc_p, 4),
            "mz_beta": round(mz_b, 4),
            "pt_p_value": round(pt_p, 4),
            "cw_p_value": round(cw_p, 4),
            "delta_cer_bps": round(dcer_bps, 2),
            "dsr": round(dsr_val, 4),
            "ccc": round(ccc_val, 4),
            "high_conviction_da": round(hi_conv_da, 4),
            "real_hit_40": mag_metrics["real_hit_40"],
            "big_real_hit_40": mag_metrics["big_real_hit_40"],
            "tiny_false_hit_rate": mag_metrics["tiny_false_hit_rate"],
            "r2_zero": mag_metrics["r2_zero"],
            "scenario_rh40": scen_metrics["scenario_mid_rh40"],
            "scenario_profit_factor": scen_metrics["scenario_profit_factor"],
        },
        spec.key,
    )

    summary = LongTermValidationSummary(
        horizon_key=spec.key,  # type: ignore[arg-type]
        horizon_weeks=H,
        purge_gap_weeks=H,
        annualisation=spec.annualisation,
        n_folds=len(folds),
        n_purged_oos_samples=int(len(oof)),
        n_non_overlapping_samples=int(no.size),
        directional_accuracy=round(da_all, 4),
        non_overlapping_da=round(da_no, 4),
        mae_vs_naive_zero=mae_zero,
        mae_vs_theta=round(_safe_ratio(mae, float(np.mean(np.abs(y - p_theta)))), 4),
        theta_directional_accuracy=round(directional_accuracy(y, p_theta), 4),
        sharpe_ratio=sharpe_unadjusted,
        non_overlapping_sharpe=round(simple_sharpe(strat[no], spec.annualisation), 4),
        pi80_coverage=pi80_cov,
        pi50_coverage=round(_coverage(y, q_arr[:, 1], q_arr[:, 3]), 4),
        pinball_loss_mean=round(pinball_model, 6),
        pinball_skill_vs_empirical=round(1.0 - _safe_ratio(pinball_model, pinball_emp), 4),
        brier_score=brier_model,
        brier_score_prior_baseline=brier_prior,
        regime_accuracy=round(float(np.mean(np.argmax(proba, axis=1) == cls)), 4),
        quantile_crossing_rate=q_cross_rate,
        sized_sharpe_ratio=round(sized_sharpe, 4),
        magnitude_ratio=round(mag_ratio, 4),
        pearson_r=round(pearson_r, 4),
        madl_skill=round(madl_skill, 4),
        direction_magnitude_score=round(dir_mag_score, 4),
        crps_skill=round(crps_sk, 4),
        winkler_skill=round(wink_sk, 4),
        cc_p_value=round(cc_p, 4),
        mz_beta=round(mz_b, 4),
        pt_p_value=round(pt_p, 4),
        cw_p_value=round(cw_p, 4),
        balanced_da=round(bal_da, 4),
        delta_cer_bps=round(dcer_bps, 2),
        dsr=round(dsr_val, 4),
        ccc=round(ccc_val, 4),
        high_conviction_da=round(hi_conv_da, 4),
        consensus_active_da=round(cons_active_da, 4),
        consensus_active_coverage=round(cons_active_cov, 4),
        real_hit_40=mag_metrics["real_hit_40"],
        big_real_hit_40=mag_metrics["big_real_hit_40"],
        tiny_false_hit_rate=mag_metrics["tiny_false_hit_rate"],
        r2_zero=mag_metrics["r2_zero"],
        scenario_rh40=scen_metrics["scenario_mid_rh40"],
        scenario_profit_factor=scen_metrics["scenario_profit_factor"],
        quality_gate_passed=gate_report.passed,
        quality_gate_score=gate_report.quality_score,
        quality_gate_reasons=gate_report.blocking_reasons,
        quality_gate_warnings=gate_report.warnings,
        folds=folds,
    )
    abs_norm_res = (np.abs(y - p) / oof["sigma_h"].to_numpy())[-156:]
    return WalkForwardHorizonResult(
        summary=summary,
        oof_abs_norm_residuals=abs_norm_res,
        oof_shrinkage_alpha=final_alpha,
        oof_frame=oof,
        oof_cqr_score=live_cqr_score,
        oof_cqr_applied=live_cqr_applied,
        oof_proba_loc_scale=final_proba_ls,
        oof_proba_sigma_scale=final_proba_ss,
    )


def run_purged_walk_forward_suite(
    panel: pd.DataFrame,
    *,
    n_folds: int = 10,
    params: LongTermModelParams = DEFAULT_PARAMS,
) -> dict[str, WalkForwardHorizonResult]:
    theta = compute_theta_components(
        panel["target_log_price"].to_numpy(dtype=np.float64), lookback=params.theta_lookback
    )
    out: dict[str, WalkForwardHorizonResult] = {}
    for key, spec in HORIZONS.items():
        # Schema-only candidate universe so feature coverage & core-tier selection
        # happen strictly fold-causally inside fit_ensemble(frame, tr, ...).
        features = select_candidate_feature_universe(panel, horizon_weeks=spec.weeks)
        frame = build_horizon_frame(panel, spec, features)
        res = run_horizon_walk_forward(frame, theta, params=params, n_folds=n_folds)
        if res is not None:
            out[key] = res
    return out
