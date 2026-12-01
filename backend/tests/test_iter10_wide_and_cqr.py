"""Regression & contract tests for Iteration 10 upgrades:
- Causal HG=F_emfx_stretch_10d feature & Core-5 fallback
- Orthogonal 4-factor Wide prior & Wide-and-Deep blend bounds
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
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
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
    assert "HG=F_emfx_stretch_10d" in tv_u_single


def test_orthogonal_4f_wide_prior_legacy_fallback_and_blend_bounds():
    rng = np.random.default_rng(42)
    n = 280
    dates = pd.bdate_range("2024-01-02", periods=n)
    f1 = rng.normal(0.0, 1.0, n)
    f2 = rng.normal(0.0, 0.5, n)
    f3 = rng.normal(0.0, 1.0, n)
    f4 = rng.normal(0.0, 0.04, n)
    y = 0.010 * f1 + 0.008 * f2 - 0.012 * f3 - 0.010 * f4 + rng.normal(0.0, 0.015, n)

    df = pd.DataFrame(
        {
            "HG=F_signed_vol_ratio": f1,
            "HG=F_emfx_stretch_10d": f2,
            "CL=F_risk_adj_ret10": f3,
            "GXC_ret20": f4,
            "target_5d_log_return": y,
        },
        index=dates,
    )
    prior = fit_causal_linear_prior(df, train_end_pos=200)
    assert prior["enabled"] is True
    assert prior["model_family"] == "causal_zero_intercept_ridge_v2"
    assert prior["alpha"] == pytest.approx(100.0)
    assert tuple(prior["features"]) == CORE_LINEAR_PRIOR_FEATURES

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
    assert 0.50 <= float(blend["w_prior"]) <= 0.85
    assert 0.25 <= float(blend["tft_scale"]) <= 1.0

    # Minimal legacy DataFrame automatically falls back to legacy core features
    df_legacy = pd.DataFrame(
        {
            "HG=F_ret5": rng.normal(0.0, 0.02, n),
            "HG=F_close_sma_20_ratio": rng.normal(0.0, 0.03, n),
            "HG=F_signed_vol_ratio": f1,
            "macro_fair_value_zscore": rng.normal(0.0, 1.0, n),
            "target_5d_log_return": y,
        },
        index=dates,
    )
    prior_leg = fit_causal_linear_prior(df_legacy, train_end_pos=200)
    assert prior_leg["enabled"] is True
    assert len(prior_leg["features"]) >= 3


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
