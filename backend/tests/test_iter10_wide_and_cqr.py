"""Regression & contract tests for Iteration 10 & 11 upgrades:
- Causal HG=F_emfx_stretch_10d & Iteration 11 structural copper factors + Core-5 fallback
- Sign-guarded 6-factor Wide prior & Wide-and-Deep blend bounds + legacy fallback
- V6 Single-Scaled Multiplicative CQR & legacy V1/V5 backward compatibility
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.features import generate_symbol_features
from deep_learning.calibration.conformal import apply_weekly_cqr, fit_weekly_cqr
from deep_learning.calibration.hybrid import (
    CORE_LINEAR_PRIOR_FEATURES,
    apply_theta_hybrid_shift_to_path,
    fit_causal_linear_prior,
    fit_linear_hybrid_blend,
    predict_causal_linear_prior,
)
from deep_learning.config import get_tft_config
from deep_learning.data import feature_store


def _make_px_df(seed: int, start_price: float, daily_vol: float, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = start_price * np.exp(np.cumsum(rng.normal(0.0, daily_vol, n)))
    open_ = np.roll(close, 1)
    open_[0] = start_price * 0.998
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.012, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.012, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": np.full(n, 1000.0),
        },
        index=dates,
    )


def test_emfx_stretch_10d_strictly_causal_bounded_and_single_symbol_fallback(monkeypatch):
    cfg = replace(
        get_tft_config(),
        feature_store=replace(get_tft_config().feature_store, include_news_features=False, mrmr_top_k=5),
        training=replace(get_tft_config().training, val_ratio=0.12, test_ratio=0.10),
    )

    hg_a = _make_px_df(101, 4.5, 0.015)
    cew_a = _make_px_df(102, 18.0, 0.006)
    cl_a = _make_px_df(103, 72.0, 0.018)
    gxc_a = _make_px_df(104, 75.0, 0.014)

    cutoff = 160
    hg_b = hg_a.copy()
    cew_b = cew_a.copy()
    n_after = len(hg_a) - (cutoff + 1)
    ramp_up = np.power(1.015, np.arange(1, n_after + 1))
    ramp_dn = np.power(0.985, np.arange(1, n_after + 1))
    hg_b.iloc[cutoff + 1 :, hg_b.columns.get_loc("close")] *= ramp_up
    hg_b.iloc[cutoff + 1 :, hg_b.columns.get_loc("adj_close")] *= ramp_up
    cew_b.iloc[cutoff + 1 :, cew_b.columns.get_loc("close")] *= ramp_dn
    cew_b.iloc[cutoff + 1 :, cew_b.columns.get_loc("adj_close")] *= ramp_dn

    monkeypatch.setattr(feature_store, "load_training_symbols", lambda: ["HG=F", "CL=F", "CEW", "GXC"])
    monkeypatch.setattr("deep_learning.data.lme_warehouse.fetch_lme_data", lambda *_a, **_kw: pd.DataFrame())
    monkeypatch.setattr("deep_learning.data.futures_curve.build_futures_features_from_yfinance", lambda *_a, **_kw: pd.DataFrame())

    monkeypatch.setattr(
        feature_store,
        "_build_price_features",
        lambda *_a, **_kw: (hg_a, generate_symbol_features(hg_a, "HG=F", include_raw_ma=False)),
    )
    monkeypatch.setattr(
        "app.features.load_multi_price_data",
        lambda *_a, **_kw: {"CL=F": cl_a, "CEW": cew_a, "GXC": gxc_a},
    )
    df_a, _, _, _, _ = feature_store.build_tft_dataframe(object(), cfg, apply_mrmr=False, use_snapshot=False)

    monkeypatch.setattr(
        feature_store,
        "_build_price_features",
        lambda *_a, **_kw: (hg_b, generate_symbol_features(hg_b, "HG=F", include_raw_ma=False)),
    )
    monkeypatch.setattr(
        "app.features.load_multi_price_data",
        lambda *_a, **_kw: {"CL=F": cl_a, "CEW": cew_b, "GXC": gxc_a},
    )
    df_b, _, _, _, _ = feature_store.build_tft_dataframe(object(), cfg, apply_mrmr=False, use_snapshot=False)

    emfx_a = df_a["HG=F_emfx_stretch_10d"]
    emfx_b = df_b["HG=F_emfx_stretch_10d"]
    assert float(emfx_a.min()) > -1.0 and float(emfx_a.max()) < 1.0
    common_pre = df_a.index[df_a.index <= hg_a.index[cutoff]]
    np.testing.assert_allclose(emfx_a.loc[common_pre], emfx_b.loc[common_pre], atol=1e-12)

    # Single-symbol fallback when CEW/macros are absent
    monkeypatch.setattr(feature_store, "load_training_symbols", lambda: ["HG=F"])
    monkeypatch.setattr("app.features.load_multi_price_data", lambda *_a, **_kw: {})
    df_single, tv_u_single, _, _, _ = feature_store.build_tft_dataframe(object(), cfg, use_snapshot=False)
    assert "HG=F_emfx_stretch_10d" in df_single.columns
    assert "HG=F_ret1" in tv_u_single
    assert "HG=F_macro_equity_lead_1d" in tv_u_single


def test_iter11_structural_copper_factors_strictly_causal_and_bounded(monkeypatch):
    cfg = replace(
        get_tft_config(),
        feature_store=replace(get_tft_config().feature_store, include_news_features=False, mrmr_top_k=5),
        training=replace(get_tft_config().training, val_ratio=0.12, test_ratio=0.10),
    )

    hg_a = _make_px_df(201, 4.5, 0.014)
    bhp_a = _make_px_df(202, 55.0, 0.015)
    fxi_a = _make_px_df(203, 30.0, 0.014)
    dxy_a = _make_px_df(204, 100.0, 0.007)
    pl_a = _make_px_df(205, 950.0, 0.013)
    cl_a = _make_px_df(206, 72.0, 0.016)
    cew_a = _make_px_df(207, 18.0, 0.006)

    cutoff = 160
    n_after = len(hg_a) - (cutoff + 1)
    ramp_up = np.power(1.018, np.arange(1, n_after + 1))
    ramp_dn = np.power(0.982, np.arange(1, n_after + 1))

    def _shock(df: pd.DataFrame, ramp: np.ndarray) -> pd.DataFrame:
        out = df.copy()
        for col in ("open", "high", "low", "close", "adj_close"):
            out.iloc[cutoff + 1 :, out.columns.get_loc(col)] *= ramp
        return out

    hg_b = _shock(hg_a, ramp_up)
    bhp_b = _shock(bhp_a, ramp_dn)
    fxi_b = _shock(fxi_a, ramp_dn)
    dxy_b = _shock(dxy_a, ramp_up)
    pl_b = _shock(pl_a, ramp_dn)

    monkeypatch.setattr(
        feature_store,
        "load_training_symbols",
        lambda: ["HG=F", "BHP", "FXI", "DX-Y.NYB", "PL=F", "CL=F", "CEW"],
    )
    monkeypatch.setattr("deep_learning.data.lme_warehouse.fetch_lme_data", lambda *_a, **_kw: pd.DataFrame())
    monkeypatch.setattr("deep_learning.data.futures_curve.build_futures_features_from_yfinance", lambda *_a, **_kw: pd.DataFrame())

    monkeypatch.setattr(
        feature_store,
        "_build_price_features",
        lambda *_a, **_kw: (hg_a, generate_symbol_features(hg_a, "HG=F", include_raw_ma=False)),
    )
    monkeypatch.setattr(
        "app.features.load_multi_price_data",
        lambda *_a, **_kw: {"BHP": bhp_a, "FXI": fxi_a, "DX-Y.NYB": dxy_a, "PL=F": pl_a, "CL=F": cl_a, "CEW": cew_a},
    )
    df_a, _, _, _, _ = feature_store.build_tft_dataframe(object(), cfg, apply_mrmr=False, use_snapshot=False)

    monkeypatch.setattr(
        feature_store,
        "_build_price_features",
        lambda *_a, **_kw: (hg_b, generate_symbol_features(hg_b, "HG=F", include_raw_ma=False)),
    )
    monkeypatch.setattr(
        "app.features.load_multi_price_data",
        lambda *_a, **_kw: {"BHP": bhp_b, "FXI": fxi_b, "DX-Y.NYB": dxy_b, "PL=F": pl_b, "CL=F": cl_a, "CEW": cew_a},
    )
    df_b, _, _, _, _ = feature_store.build_tft_dataframe(object(), cfg, apply_mrmr=False, use_snapshot=False)

    common_pre = df_a.index[df_a.index <= hg_a.index[cutoff]]
    for col in (
        "HG=F_macro_equity_lead_1d",
        "HG=F_miner_copper_lead_5d",
        "HG=F_fx_copper_val_20d",
        "HG=F_clv_1d",
        "HG=F_metal_pl_spread_10d",
    ):
        assert col in df_a.columns
        assert float(df_a[col].std()) > 1e-8
        assert float(df_a[col].min()) >= -6.0 and float(df_a[col].max()) <= 6.0
        np.testing.assert_allclose(df_a.loc[common_pre, col], df_b.loc[common_pre, col], atol=1e-12)
    assert float(df_a["HG=F_clv_1d"].min()) >= -1.0 and float(df_a["HG=F_clv_1d"].max()) <= 1.0


def test_structural_6f_sign_guarded_wide_prior_and_blend_bounds():
    rng = np.random.default_rng(42)
    n = 280
    dates = pd.bdate_range("2024-01-02", periods=n)
    f1 = rng.normal(0.0, 1.0, n)   # macro_equity_lead_1d (+)
    f2 = rng.normal(0.0, 1.0, n)   # miner_copper_lead_5d (+)
    f3 = rng.normal(0.0, 1.0, n)   # fx_copper_val_20d (+)
    f4 = rng.normal(0.0, 1.0, n)   # signed_vol_ratio (+)
    f5 = rng.normal(0.0, 0.5, n)   # clv_1d (-)
    f6 = rng.normal(0.0, 1.0, n)   # metal_pl_spread_10d (+)
    # True weights respect structural signs except f4 which intentionally has wrong negative sample corr
    y = 0.010 * f1 + 0.009 * f2 + 0.008 * f3 - 0.012 * f4 - 0.010 * f5 + 0.009 * f6 + rng.normal(0.0, 0.012, n)

    df = pd.DataFrame(
        {
            "HG=F_macro_equity_lead_1d": f1,
            "HG=F_miner_copper_lead_5d": f2,
            "HG=F_fx_copper_val_20d": f3,
            "HG=F_signed_vol_ratio": f4,
            "HG=F_clv_1d": f5,
            "HG=F_metal_pl_spread_10d": f6,
            "target_5d_log_return": y,
        },
        index=dates,
    )
    prior = fit_causal_linear_prior(df, train_end_pos=200)
    assert prior["enabled"] is True
    assert prior["model_family"] == "causal_sign_guarded_ridge_v3"
    assert prior["alpha"] == pytest.approx(45.0)
    assert tuple(prior["features"]) == CORE_LINEAR_PRIOR_FEATURES
    # Verify convex sign constraints: positive factors >= 0, clv_1d <= 0, wrong-sign f4 clamped to 0.0
    coefs = dict(zip(prior["features"], prior["coef"]))
    assert coefs["HG=F_macro_equity_lead_1d"] > 0.0
    assert coefs["HG=F_miner_copper_lead_5d"] > 0.0
    assert coefs["HG=F_fx_copper_val_20d"] > 0.0
    assert coefs["HG=F_signed_vol_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert coefs["HG=F_clv_1d"] < 0.0
    assert coefs["HG=F_metal_pl_spread_10d"] > 0.0

    val_pred = predict_causal_linear_prior(df, np.arange(205, 260), prior)
    assert val_pred is not None and len(val_pred) == 55
    val_y = y[205:260]
    tft_val = 0.30 * val_y + 0.004 + rng.normal(0.0, 0.025, len(val_y))
    blend = fit_linear_hybrid_blend(
        val_y,
        tft_val,
        val_pred,
        linear_prior_params=prior,
        tft_train_mean=0.004,
    )
    assert blend["enabled"] is True
    assert blend["combine_mode"] == "orthogonal_additive"
    assert blend["prior_feature"] == "causal_core6_structural_ridge_5d"
    assert 1.05 <= float(blend["w_prior"]) <= 1.25
    assert 0.25 <= float(blend["tft_scale"]) <= 1.0

    # Verify apply_theta_hybrid_shift_to_path in both orthogonal_additive and legacy convex modes
    base_path = np.tile(np.array([[-0.006, -0.004, -0.002, 0.002, 0.004, 0.006, 0.008]]), (3, 5, 1))
    prior_vec = np.array([0.010, -0.015, 0.005])
    orth_blend = {
        "enabled": True,
        "combine_mode": "orthogonal_additive",
        "w_tft": 0.50,
        "w_theta": 0.95,
        "w_prior": 0.95,
        "tft_train_mean": 0.002,
        "tft_scale": 1.0,
    }
    shifted_orth = apply_theta_hybrid_shift_to_path(
        base_path, prior_vec, hybrid_blend=orth_blend, already_ordered=True
    )
    expected_orth = 0.50 * (0.010 - 0.002) + 0.95 * prior_vec
    np.testing.assert_allclose(shifted_orth[:, :, 3].sum(axis=1), expected_orth, atol=1e-10)
    assert np.all(np.diff(shifted_orth, axis=-1) > 0.0)

    legacy_conv_blend = {
        "enabled": True,
        "w_tft": 0.20,
        "w_theta": 0.80,
        "tft_train_mean": 0.002,
        "tft_scale": 1.0,
    }
    shifted_conv = apply_theta_hybrid_shift_to_path(
        base_path, prior_vec, hybrid_blend=legacy_conv_blend, already_ordered=True
    )
    expected_conv = 0.20 * (0.010 - 0.002) + 0.80 * prior_vec
    np.testing.assert_allclose(shifted_conv[:, :, 3].sum(axis=1), expected_conv, atol=1e-10)
    assert np.all(np.diff(shifted_conv, axis=-1) > 0.0)

    # Minimal legacy DataFrame automatically falls back to legacy core features
    df_legacy = pd.DataFrame(
        {
            "HG=F_ret5": rng.normal(0.0, 0.02, n),
            "HG=F_close_sma_20_ratio": rng.normal(0.0, 0.03, n),
            "HG=F_signed_vol_ratio": np.abs(f1) + rng.normal(0.0, 0.2, n),
            "macro_fair_value_zscore": rng.normal(0.0, 1.0, n),
            "target_5d_log_return": y,
        },
        index=dates,
    )
    prior_leg = fit_causal_linear_prior(df_legacy, train_end_pos=200)
    assert prior_leg["enabled"] is True
    assert len(prior_leg["features"]) >= 3


def test_causal_linear_prior_vol_regime_signs_causality_and_fail_open():
    import json

    rng = np.random.default_rng(2027)
    n = 360
    dates = pd.bdate_range("2022-01-03", periods=n)
    rv = np.where(np.arange(n) < 180, rng.uniform(0.008, 0.011, n), rng.uniform(0.022, 0.032, n))
    is_hi = rv > 0.016

    f1 = rng.normal(0.0, 0.015, n)
    f2 = rng.normal(0.0, 0.020, n)
    f3 = rng.normal(0.0, 0.020, n)
    f4 = rng.normal(0.0, 0.30, n)
    f5 = rng.uniform(-1.0, 1.0, n)
    f6 = rng.normal(0.0, 0.020, n)
    sma20 = rng.normal(0.0, 0.025, n)
    ret5 = rng.normal(0.0, 0.020, n)

    # Low vol: positive core leads; high vol: strong mean-reversion on sma20 & ret5
    y = (
        0.35 * f1
        + 0.25 * f3
        - 0.010 * f5
        + np.where(is_hi, -0.45 * sma20 - 0.40 * ret5, 0.35 * f2 + 0.25 * f6)
        + rng.normal(0.0, 0.008, n)
    )
    df = pd.DataFrame(
        {
            "HG=F_macro_equity_lead_1d": f1,
            "HG=F_miner_copper_lead_5d": f2,
            "HG=F_fx_copper_val_20d": f3,
            "HG=F_signed_vol_ratio": f4,
            "HG=F_clv_1d": f5,
            "HG=F_metal_pl_spread_10d": f6,
            "HG=F_close_sma_20_ratio": sma20,
            "HG=F_ret5": ret5,
            "realized_vol_20d": rv,
            "target_5d_log_return": y,
        },
        index=dates,
    )

    train_end = 260
    prior = fit_causal_linear_prior(df, train_end_pos=train_end, horizon=5)
    assert prior["enabled"] is True
    assert "vol_regime" in prior and prior["vol_regime"]["enabled"] is True
    vr = prior["vol_regime"]
    hi_coefs = dict(zip(vr["high"]["features"], vr["high"]["coef"]))
    assert hi_coefs["HG=F_close_sma_20_ratio"] < 0.0
    assert hi_coefs["HG=F_ret5"] < 0.0
    assert hi_coefs["HG=F_macro_equity_lead_1d"] >= 0.0
    assert hi_coefs["HG=F_clv_1d"] <= 0.0

    # Pure JSON roundtrip
    prior_rt = json.loads(json.dumps(prior))

    # Strict mutant invariance: mutate >= train_end and verify bit-identical weights & <= cut preds
    df_mut = df.copy()
    for col in df_mut.columns:
        df_mut.iloc[train_end:, df_mut.columns.get_loc(col)] = 9.9
    prior_mut = fit_causal_linear_prior(df_mut, train_end_pos=train_end, horizon=5)
    assert prior_mut["vol_regime"]["log_rv_median"] == vr["log_rv_median"]
    assert prior_mut["vol_regime"]["log_rv_scale"] == vr["log_rv_scale"]
    np.testing.assert_allclose(prior_mut["vol_regime"]["low"]["coef"], vr["low"]["coef"], atol=0.0)
    np.testing.assert_allclose(prior_mut["vol_regime"]["high"]["coef"], vr["high"]["coef"], atol=0.0)

    pred_clean = predict_causal_linear_prior(df, np.arange(0, train_end), prior_rt)
    pred_mut = predict_causal_linear_prior(df_mut, np.arange(0, train_end), prior_mut)
    assert pred_clean is not None and pred_mut is not None
    assert float(np.max(np.abs(pred_clean - pred_mut))) == 0.0

    # Fail-open to top-level static Ridge when realized_vol_20d is missing at inference time
    df_no_rv = df.drop(columns=["realized_vol_20d"])
    pred_fallback = predict_causal_linear_prior(df_no_rv, np.arange(260, 320), prior_rt)
    prior_static_only = {k: v for k, v in prior_rt.items() if k != "vol_regime"}
    pred_static = predict_causal_linear_prior(df_no_rv, np.arange(260, 320), prior_static_only)
    assert pred_fallback is not None and pred_static is not None
    np.testing.assert_allclose(pred_fallback, pred_static, atol=0.0)


def test_mult_cqr_invariance_monotonicity_stress_tightening_and_legacy_compat():
    rng = np.random.default_rng(7)
    n = 140
    vols = rng.uniform(0.008, 0.022, size=n)
    y = rng.normal(0.0, vols * 2.2)

    # 1) Over-dispersed raw cone should tighten (k_80 < 1.0)
    q50 = rng.normal(0.0, 0.003, size=n)
    offsets_wide = np.array([-0.14, -0.09, -0.04, 0.0, 0.04, 0.09, 0.14])
    pred_wide = q50[:, None] + offsets_wide[None, :]
    cqr_wide = fit_weekly_cqr(y, pred_wide, realized_vol=vols)
    assert cqr_wide["method"] == "mult_cqr_vol_normalized"
    assert float(cqr_wide["prior_vol_power"]) == pytest.approx(0.80)
    assert float(cqr_wide["k_80"]) < 1.0
    cal_wide = apply_weekly_cqr(pred_wide, cqr_params=cqr_wide, realized_vol=vols)
    np.testing.assert_allclose(cal_wide[:, 3], q50, atol=1e-12)
    assert np.all(np.diff(cal_wide, axis=1) > 0.0)

    # 2) Under-dispersed raw cone should widen (k_80 > 1.0) + stress_width > calm_width
    offsets_narrow = np.array([-0.02, -0.012, -0.006, 0.0, 0.006, 0.012, 0.02])
    pred_narrow = q50[:, None] + offsets_narrow[None, :]
    cqr_narrow = fit_weekly_cqr(y, pred_narrow, realized_vol=vols)
    assert float(cqr_narrow["k_80"]) > 1.0
    single = pred_narrow[0]
    cal_calm = apply_weekly_cqr(single, cqr_params=cqr_narrow, realized_vol=0.006)
    cal_stress = apply_weekly_cqr(single, cqr_params=cqr_narrow, realized_vol=0.030)
    assert (cal_stress[5] - cal_stress[1]) > (cal_calm[5] - cal_calm[1])
    assert np.isclose(cal_stress[3], single[3], atol=1e-12)
    assert np.all(np.diff(cal_stress) > 0.0)

    # 3) realized_vol=None handling + JSON roundtrip
    cqr_novol = fit_weekly_cqr(y, pred_narrow, realized_vol=None)
    rt = json.loads(json.dumps(cqr_novol))
    cal_novol = apply_weekly_cqr(pred_narrow, cqr_params=rt, realized_vol=None)
    assert np.all(np.diff(cal_novol, axis=1) > 0.0)
    np.testing.assert_allclose(cal_novol[:, 3], q50, atol=1e-12)

    # 4) Legacy V1 and V5 JSON artifacts still apply cleanly
    legacy_v1 = {
        "cqr_enabled": True,
        "q_hat_80": 0.005,
        "q_hat_96": 0.010,
        "median_val_vol": 0.015,
        "base_vol_power": 1.0,
    }
    legacy_v5 = fit_weekly_cqr(
        y,
        pred_narrow,
        realized_vol=vols,
        prior_blend_lambda=0.75,
        prior_student_t_df=6.0,
        base_vol_power=0.40,
        vol_clip_low=0.45,
        vol_clip_high=2.80,
        nexcp_gamma=0.985,
        left_tail_extra=0.15,
        method="ff_nexcp_vol_normalized",
    )
    for leg in (legacy_v1, legacy_v5):
        cal_leg = apply_weekly_cqr(single, cqr_params=leg, realized_vol=0.025)
        assert np.all(np.diff(cal_leg) > 0.0)
        assert np.isclose(cal_leg[3], single[3], atol=1e-12)
