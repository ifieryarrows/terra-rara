from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.commentary import _build_tft_xai_prompt_block
from app.schemas import Tactical5DScenarioBlock, WeeklyForecastBlock
from deep_learning.calibration.conformal import apply_weekly_cqr, fit_weekly_cqr
from deep_learning.calibration.tactical_5d import (
    build_tactical_5d_features,
    compute_triple_barrier_and_excursion_targets,
    fit_tactical_5d_engine,
    is_valid_tactical_5d_params,
    predict_latest_tactical_5d,
    predict_tactical_5d,
)
from deep_learning.models.tft_copper import format_prediction


def _synthetic_market_df(n: int = 360, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)

    # Inject mild causal predictability from lead signals + realistic copper vol (~1.4%/day)
    macro_lead = rng.normal(0.0, 0.01, size=n)
    miner_lead = rng.normal(0.0, 0.02, size=n)
    fx_val = rng.normal(0.0, 0.015, size=n)
    noise = rng.normal(0.0, 0.013, size=n)

    r1 = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        r1[t] = 0.25 * macro_lead[t - 1] + 0.15 * miner_lead[t - 1] + noise[t]

    close = 4.0 * np.exp(np.cumsum(r1))
    spread_hl = rng.uniform(0.004, 0.018, size=n)
    high = close * (1.0 + spread_hl * rng.uniform(0.3, 1.0, size=n))
    low = close * (1.0 - spread_hl * rng.uniform(0.3, 1.0, size=n))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(high, np.maximum(open_p, close))
    low = np.minimum(low, np.minimum(open_p, close))

    df = pd.DataFrame(
        {
            "target_open": open_p,
            "target_high": high,
            "target_low": low,
            "target_close": close,
            "target_volume": rng.uniform(1e4, 5e4, size=n),
            "observed_return_1d": r1,
            "HG=F_ret1": r1,
            "HG=F_ret5": pd.Series(r1).rolling(5, min_periods=1).sum().to_numpy(),
            "HG=F_macro_equity_lead_1d": macro_lead,
            "HG=F_miner_copper_lead_5d": miner_lead,
            "HG=F_fx_copper_val_20d": fx_val,
            "HG=F_metal_pl_spread_10d": rng.normal(0.0, 0.02, size=n),
            "macro_fair_value_zscore": rng.normal(0.0, 1.0, size=n),
            "DX_Y_NYB_ret5": rng.normal(0.0, 0.01, size=n),
            "CL=F_ret5": rng.normal(0.0, 0.03, size=n),
            "GXC_ret20": rng.normal(0.0, 0.04, size=n),
            "realized_vol_20d": pd.Series(r1).rolling(20, min_periods=5).std().ffill().fillna(0.014).to_numpy(),
            "target": r1,
        },
        index=dates,
    )
    df["target_5d_log_return"] = np.log(df["target_close"].shift(-5) / df["target_close"])
    return df


def test_tactical_5d_features_strict_causality_mutant() -> None:
    df = _synthetic_market_df(200, seed=11)
    cut = 140
    df_mut = df.copy()
    for col in df_mut.select_dtypes(include=[np.number]).columns:
        df_mut.iloc[cut + 1 :, df_mut.columns.get_loc(col)] *= 1.65

    x_clean, names_clean, rv_clean = build_tactical_5d_features(df)
    x_mut, names_mut, rv_mut = build_tactical_5d_features(df_mut)
    assert names_clean == names_mut
    assert float(np.max(np.abs(x_clean[: cut + 1] - x_mut[: cut + 1]))) == 0.0
    assert float(np.max(np.abs(rv_clean[: cut + 1] - rv_mut[: cut + 1]))) == 0.0


def test_triple_barrier_and_excursion_targets_ohlc_and_close_only() -> None:
    dates = pd.bdate_range("2024-01-01", periods=15)
    # Row 0: hits upper barrier on day 2 (+4% high vs +0.85*0.02=+1.7%)
    # Row 1: hits lower barrier on day 1 (-4% low)
    # Row 2: stays inside barriers on days 3..7, small close change -> RANGE (1)
    closes = np.array([100.0] * 15, dtype=np.float64)
    highs = np.array([100.2] * 15, dtype=np.float64)
    lows = np.array([99.8] * 15, dtype=np.float64)

    highs[2] = 104.5
    lows[2] = 95.0  # row 1 sees day 1=idx2 hit both; close[2]=100.0 >= 100.0 -> tie breaks BULL
    lows[3] = 96.0  # row 2 day 1=idx3 hits lower only? Let's keep row 2 clean by shifting:
    lows[3] = 99.7
    lows[1] = 100.0

    # Construct explicit deterministic paths
    c_arr = np.full(16, 100.0)
    h_arr = np.full(16, 100.3)
    l_arr = np.full(16, 99.7)
    # Origin 0: day 2 (idx 2) hits upper barrier 104.0 cleanly
    h_arr[2] = 104.0
    # Origin 6: day 2 (idx 8) hits lower barrier 95.5 cleanly
    l_arr[8] = 95.5
    # Origin 10: days 11..15 stay inside [99.7, 100.3], close[15]=100.1 -> RANGE (1)
    c_arr[15] = 100.1

    df_ohlc = pd.DataFrame(
        {"target_close": c_arr, "target_high": h_arr, "target_low": l_arr},
        index=pd.bdate_range("2024-01-01", periods=16),
    )
    sigma_5d = np.full(16, 0.02, dtype=np.float64)
    tgt = compute_triple_barrier_and_excursion_targets(
        df_ohlc, sigma_5d, horizon=5, barrier_kappa=0.85, close_thresh=0.50
    )

    assert tgt["y_cls"][0] == 2  # BULL
    assert tgt["mfe_5d"][0] == pytest.approx(math.log(104.0 / 100.0), abs=1e-6)
    assert tgt["mae_5d"][0] >= 0.0
    assert tgt["y_cls"][6] == 0  # BEAR
    assert tgt["mae_5d"][6] == pytest.approx(-math.log(95.5 / 100.0), abs=1e-6)
    assert tgt["y_cls"][10] == 1  # RANGE
    assert np.all(tgt["y_cls"][-5:] == -1)
    assert np.all(np.isnan(tgt["r_5d"][-5:]))

    # Close-only fallback
    df_close = pd.DataFrame(
        {"target_5d_log_return": np.concatenate([np.array([0.03, -0.03, 0.001] * 3), np.full(5, np.nan)])},
        index=pd.bdate_range("2024-01-01", periods=14),
    )
    tgt_c = compute_triple_barrier_and_excursion_targets(df_close, np.full(14, 0.02), horizon=5)
    assert list(tgt_c["y_cls"][:3]) == [2, 0, 1]
    assert np.all(tgt_c["mfe_5d"][:9] >= 0.0)
    assert np.all(tgt_c["mae_5d"][:9] >= 0.0)


def test_fit_predict_roundtrip_and_consensus_downgrade() -> None:
    df = _synthetic_market_df(380, seed=19)
    train_end_pos = 270
    val_pos = np.arange(275, 340, dtype=int)

    params = fit_tactical_5d_engine(
        df,
        train_end_pos=train_end_pos,
        val_origin_pos=val_pos,
        horizon=5,
    )
    assert is_valid_tactical_5d_params(params) is True
    assert params["version"] == 8
    assert params["model_family"] == "tactical_5d_2pillar_volregime_v8_json"
    assert params["excursion_mode"] == "affine_return"
    assert params["barrier_scale_mode"] == "rv20_5d"
    assert params["dir_target_mode"] == "breakout_settled_close"
    assert params["max_pillar_opposition"] == pytest.approx(0.15)
    assert params["physical_pillar_enabled"] is False
    assert 1.0 <= float(params["brk_temperature"]) <= 3.0
    assert 1.0 <= float(params["dir_temperature"]) <= 2.5
    assert all(float(c) >= 0.0 for c in params["dir_coef"])
    assert float(params["mfe_scale"]) == 1.0
    assert float(params["mae_scale"]) == 1.0

    rt = json.loads(json.dumps(params))
    assert is_valid_tactical_5d_params(rt) is True

    test_pos = np.arange(345, 375, dtype=int)
    out = predict_tactical_5d(df, rt, positions=test_pos)
    prob_sums = out["p_bear"] + out["p_range"] + out["p_bull"]
    np.testing.assert_allclose(prob_sums, 1.0, atol=1e-7)
    assert np.all((out["p_breakout"] >= 0.0) & (out["p_breakout"] <= 1.0))
    assert np.all((out["p_bull_given_brk"] >= 0.0) & (out["p_bull_given_brk"] <= 1.0))
    assert np.all(out["mfe_5d"] > 0.0)
    assert np.all(out["mae_5d"] > 0.0)
    assert np.all(out["cond_bull_ret"] > 0.0)
    assert np.all(out["cond_bear_ret"] > 0.0)
    assert np.all((out["skew_tilt"] >= -0.35) & (out["skew_tilt"] <= 0.35))

    # Force a clear bullish call with moderate p_bull_given_brk=0.55, then contradict with stack_q50
    bull_rt = dict(rt)
    bull_rt["dir_prob_threshold"] = 0.515
    bull_rt["min_dir_shift"] = 0.0
    bull_rt["min_signal_z"] = 0.0
    bull_rt["prob_margin"] = 0.025
    bull_rt["min_breakout_prob"] = 0.45
    bull_rt["brk_coef"] = [0.0] * len(bull_rt["brk_features"])
    bull_rt["dir_coef"] = [0.0] * len(bull_rt["dir_features"])
    # p_breakout = 0.70, p_bull_given_brk = 0.55 -> p_bull=0.385, p_bear=0.315, margin=0.070 >= 0.045
    bull_rt["brk_intercept"] = math.log(0.70 / 0.30)
    bull_rt["dir_intercept"] = math.log(0.55 / 0.45)
    bull_rt["brk_temperature"] = 1.0
    bull_rt["dir_temperature"] = 1.0

    unblocked = predict_tactical_5d(df, bull_rt, positions=[370], stack_q50=0.001)
    assert unblocked["stance"][0] == "BULLISH"
    assert bool(unblocked["signal_active"][0]) is True

    # Contradiction requires p_bull_given_brk >= 0.53 + 0.04 = 0.57, so 0.55 downgrades to RANGE_BOUND
    downgraded = predict_tactical_5d(df, bull_rt, positions=[370], stack_q50=-0.010)
    assert downgraded["stance"][0] == "RANGE_BOUND"
    assert bool(downgraded["signal_active"][0]) is False
    assert np.isnan(downgraded["primary_scenario_return"][0])

    latest = predict_latest_tactical_5d(df, rt, reference_price=4.50)
    assert latest is not None
    assert latest["enabled"] is True
    assert latest["mfe_5d_price"] > 4.50
    assert latest["mae_5d_price"] < 4.50

    assert predict_latest_tactical_5d(df, {"enabled": False}, reference_price=4.50) is None


def test_asymmetric_cqr_skew_two_sided_multipliers_and_legacy_compat() -> None:
    rng = np.random.default_rng(101)
    n = 160
    vols = rng.uniform(0.010, 0.025, size=n)
    # Strongly upside-skewed residuals: upper tail much wider than lower tail
    y = np.where(
        rng.random(n) > 0.45,
        np.abs(rng.normal(0.0, vols * 3.0)),
        -np.abs(rng.normal(0.0, vols * 1.1)),
    )
    q50 = rng.normal(0.0, 0.003, size=n)
    offsets = np.array([-0.06, -0.035, -0.018, 0.0, 0.018, 0.035, 0.06])
    raw_q = q50[:, None] + offsets[None, :]
    skew_vals = rng.uniform(-0.35, 0.35, size=n)

    cqr = fit_weekly_cqr(
        y,
        raw_q,
        realized_vol=vols,
        skew_tilt=skew_vals,
        prior_blend_lambda=0.35,
        method="asymmetric_cqr_vol_normalized",
    )
    assert cqr["method"] == "asymmetric_cqr_vol_normalized"
    assert cqr["skew_tilt_enabled"] is True
    assert abs(float(cqr["k_80_hi"]) - float(cqr["k_80_lo"])) > 0.03
    assert float(cqr["k_80_hi"]) > float(cqr["k_80_lo"])

    # Verify skew_tilt directionality on single sample
    sample = raw_q[0]
    cal_pos = apply_weekly_cqr(sample, cqr_params=cqr, realized_vol=vols[0], skew_tilt=0.40)
    cal_neg = apply_weekly_cqr(sample, cqr_params=cqr, realized_vol=vols[0], skew_tilt=-0.40)
    up_pos = cal_pos[5] - cal_pos[3]
    lo_pos = cal_pos[3] - cal_pos[1]
    up_neg = cal_neg[5] - cal_neg[3]
    lo_neg = cal_neg[3] - cal_neg[1]
    assert (up_pos / lo_pos) > (up_neg / lo_neg)

    # Exact q50 invariance and strict monotonicity
    cal_all = apply_weekly_cqr(raw_q, cqr_params=cqr, realized_vol=vols, skew_tilt=skew_vals)
    np.testing.assert_allclose(cal_all[:, 3], q50, atol=1e-12)
    assert np.all(np.diff(cal_all, axis=1) > 0.0)

    # format_prediction integration with skew_tilt
    daily_path = np.tile(np.array([[-0.015, -0.008, -0.004, 0.001, 0.004, 0.008, 0.015]]), (5, 1))
    res_pos = format_prediction(
        daily_path,
        baseline_price=4.5,
        weekly_cqr_params=cqr,
        realized_vol=0.015,
        skew_tilt=0.40,
        already_ordered=True,
    )
    res_neg = format_prediction(
        daily_path,
        baseline_price=4.5,
        weekly_cqr_params=cqr,
        realized_vol=0.015,
        skew_tilt=-0.40,
        already_ordered=True,
    )
    assert res_pos["weekly_return"] == pytest.approx(res_neg["weekly_return"], abs=1e-12)
    assert res_pos["weekly_return_q90_calibrated"] > res_neg["weekly_return_q90_calibrated"]
    assert res_neg["weekly_return_q10_calibrated"] < res_pos["weekly_return_q10_calibrated"]


def test_schema_and_commentary_tactical_5d_wiring() -> None:
    block = Tactical5DScenarioBlock(
        enabled=True,
        engine_version="tactical_5d_decoupled_v1_json",
        stance="BULLISH",
        signal_active=True,
        prob_bull=0.52,
        prob_range=0.28,
        prob_bear=0.20,
        mfe_5d_return=0.036,
        mae_5d_return=-0.018,
        excursion_asymmetry=2.0,
        primary_scenario_return=0.031,
        primary_scenario_price=4.64,
        invalidation_return=-0.0144,
        invalidation_price=4.435,
        risk_reward_ratio=2.15,
        skew_tilt=0.24,
    )
    wf = WeeklyForecastBlock(
        expected_return=0.004,
        q10_return=-0.025,
        q90_return=0.038,
        calibrated=True,
        tactical_5d=block,
    )
    assert wf.tactical_5d is not None and wf.tactical_5d.stance == "BULLISH"

    prompt = _build_tft_xai_prompt_block(
        tft_summary={
            "primary_forecast_return": 0.004,
            "primary_forecast_q10": -0.025,
            "primary_forecast_q90": 0.038,
            "direction": "BULLISH",
            "risk_level": "MEDIUM",
            "tactical_5d": block.model_dump(),
        },
        tft_digest=None,
    )
    assert "Tactical 5D barrier & path excursions" in prompt
    assert "P(Bull=52%, Range=28%, Bear=20%)" in prompt
    assert "active target +3.10%" in prompt


def test_physical_5d_features_causal_lags_mutant_zero_leakage_and_two_pillar_fit() -> None:
    from deep_learning.data.physical_feeds import (
        LBS_PER_METRIC_TONNE,
        PHYSICAL_5D_FEATURE_NAMES,
        build_causal_5d_physical_features,
    )

    df = _synthetic_market_df(380, seed=31)
    idx = df.index
    n = len(idx)
    rng = np.random.default_rng(77)

    # Daily synthetic LME data (matched to idx) and weekly Tuesday CFTC COT data
    base_hg_usd_t = df["target_close"].to_numpy(dtype=np.float64) * LBS_PER_METRIC_TONNE
    lme_3m = base_hg_usd_t * np.exp(rng.normal(0.0, 0.008, size=n))
    lme_stock = 150000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)))
    lme_spread = rng.normal(0.0, 0.005, size=n)
    lme_raw = pd.DataFrame(
        {
            "lme_cash_usd_t": lme_3m * (1.0 + lme_spread),
            "lme_3m_usd_t": lme_3m,
            "lme_stock_tonnes": lme_stock,
            "lme_cash_3m_spread_pct": lme_spread,
        },
        index=idx,
    )

    tues_idx = pd.date_range(idx.min(), idx.max(), freq="W-TUE")
    cot_raw = pd.DataFrame(
        {
            "open_interest": 220000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(tues_idx)))),
            "cot_mm_net_pct_oi": rng.normal(0.0, 0.08, size=len(tues_idx)),
            "cot_prod_net_pct_oi": rng.normal(0.0, 0.08, size=len(tues_idx)),
        },
        index=tues_idx,
    )

    phys_clean = build_causal_5d_physical_features(idx, df["target_close"], lme_raw=lme_raw, cot_raw=cot_raw)
    assert list(phys_clean.columns) == list(PHYSICAL_5D_FEATURE_NAMES)
    assert np.isfinite(phys_clean.to_numpy()).all()

    # Exact +4d CFTC lag test: spike last Tuesday COT report inside future tail & verify zero effect before Sat/Mon
    cut_pos = 320
    cut_date = idx[cut_pos]
    cot_mut = cot_raw.copy()
    cot_mut.loc[cot_mut.index > (cut_date - pd.Timedelta(days=3)), "open_interest"] *= 1.75
    lme_mut = lme_raw.copy()
    lme_mut.loc[lme_mut.index >= cut_date] *= 1.75  # LME on cut_date only releases cut_date + 1d!
    close_mut = df["target_close"].copy()
    close_mut.iloc[cut_pos + 1 :] *= 1.75

    phys_mut = build_causal_5d_physical_features(idx, close_mut, lme_raw=lme_mut, cot_raw=cot_mut)
    diff_until_cut = float(np.max(np.abs(phys_clean.iloc[: cut_pos + 1].to_numpy() - phys_mut.iloc[: cut_pos + 1].to_numpy())))
    assert diff_until_cut == 0.0

    # Inject physical features into df and fit Two-Pillar v5 engine
    df_two = df.copy()
    for col in PHYSICAL_5D_FEATURE_NAMES:
        df_two[col] = phys_clean[col].to_numpy(dtype=np.float64)

    params = fit_tactical_5d_engine(
        df_two,
        train_end_pos=270,
        val_origin_pos=np.arange(275, 340, dtype=int),
        horizon=5,
    )
    assert is_valid_tactical_5d_params(params) is True
    assert params["version"] == 8
    assert params["model_family"] == "tactical_5d_2pillar_volregime_v8_json"
    assert params["dir_target_mode"] == "breakout_settled_close"
    assert params["physical_pillar_enabled"] is True
    assert params["phys_linear_prior"]["enabled"] is True
    assert all(float(c) >= 0.0 for c in params["dir_coef"])

    rt = json.loads(json.dumps(params))
    out = predict_tactical_5d(df_two, rt, positions=np.arange(345, 375, dtype=int))
    assert np.all(np.isfinite(out["p_bull"]))
    assert np.all(out["mfe_5d"] > 0.0)


def test_two_pillar_non_opposition_guard_and_legacy_compat() -> None:
    df = _synthetic_market_df(260, seed=41)
    # Attach deterministic test columns used directly by mocked causal priors
    df["realized_vol_20d"] = 0.015  # rv20*sqrt(5) ~= 0.03354
    sigma_5d = 0.015 * math.sqrt(5.0)

    rt = fit_tactical_5d_engine(
        df,
        train_end_pos=180,
        val_origin_pos=np.arange(185, 220, dtype=int),
        horizon=5,
    )
    assert is_valid_tactical_5d_params(rt) is True

    # Configure deterministic direction head (unit standardization on z_dir, z_phys)
    guard_rt = dict(rt)
    guard_rt["physical_pillar_enabled"] = True
    guard_rt["max_pillar_opposition"] = 0.15
    guard_rt["dir_prob_threshold"] = 0.515
    guard_rt["min_dir_shift"] = 0.025
    guard_rt["prob_margin"] = 0.025
    guard_rt["min_breakout_prob"] = 0.45
    guard_rt["min_signal_z"] = 0.50
    guard_rt["brk_coef"] = [0.0] * len(guard_rt["brk_features"])
    guard_rt["brk_intercept"] = math.log(0.75 / 0.25)
    guard_rt["brk_temperature"] = 1.0
    guard_rt["dir_scaler_mean"] = [0.0, 0.0]
    guard_rt["dir_scaler_scale"] = [1.0, 1.0]
    guard_rt["dir_coef"] = [1.0, 0.8]
    guard_rt["dir_intercept"] = 0.0
    guard_rt["dir_temperature"] = 1.0
    guard_rt["dir_linear_prior"] = {
        "enabled": True,
        "features": ["HG=F_macro_equity_lead_1d"],
        "scaler_mean": [0.0],
        "scaler_scale": [1.0],
        "coef": [2.0 * sigma_5d],  # z_dir == 2.0 when col == 1.0
    }
    guard_rt["phys_linear_prior"] = {
        "enabled": True,
        "features": ["HG=F_miner_copper_lead_5d"],
        "scaler_mean": [0.0],
        "scaler_scale": [1.0],
        "coef": [1.0 * sigma_5d],  # z_phys == col value
    }

    pos_agree, pos_mild, pos_oppose = 240, 241, 242
    df_case = df.copy()
    df_case["HG=F_macro_equity_lead_1d"] = 0.0
    df_case["HG=F_miner_copper_lead_5d"] = 0.0
    df_case.iloc[pos_agree, df_case.columns.get_loc("HG=F_macro_equity_lead_1d")] = 1.0
    df_case.iloc[pos_agree, df_case.columns.get_loc("HG=F_miner_copper_lead_5d")] = 0.50  # agrees
    df_case.iloc[pos_mild, df_case.columns.get_loc("HG=F_macro_equity_lead_1d")] = 1.0
    df_case.iloc[pos_mild, df_case.columns.get_loc("HG=F_miner_copper_lead_5d")] = -0.05  # within -0.15 tolerance
    df_case.iloc[pos_oppose, df_case.columns.get_loc("HG=F_macro_equity_lead_1d")] = 1.0
    df_case.iloc[pos_oppose, df_case.columns.get_loc("HG=F_miner_copper_lead_5d")] = -0.50  # opposes beyond -0.15

    out = predict_tactical_5d(df_case, guard_rt, positions=[pos_agree, pos_mild, pos_oppose])
    assert out["stance"][0] == "BULLISH"
    assert out["stance"][1] == "BULLISH"
    assert out["stance"][2] == "RANGE_BOUND"
    assert bool(out["signal_active"][2]) is False

    # Legacy compatibility: no veto when physical_pillar_enabled=False or key absent
    no_phys_rt = dict(guard_rt, physical_pillar_enabled=False)
    out_no_phys = predict_tactical_5d(df_case, no_phys_rt, positions=[pos_oppose])
    assert out_no_phys["stance"][0] == "BULLISH"

    legacy_rt = dict(guard_rt)
    legacy_rt.pop("max_pillar_opposition", None)
    out_legacy = predict_tactical_5d(df_case, legacy_rt, positions=[pos_oppose])
    assert out_legacy["stance"][0] == "BULLISH"


def test_tactical_5d_zero_off_by_one_purge_gap_0_and_honest_expectation() -> None:
    from deep_learning.calibration.volatility_stress import fit_har_gjr_volatility_stress

    df = _synthetic_market_df(320, seed=53)
    train_end_pos = 240  # exclusive boundary: train rows are [0..239]

    # Mutate strictly on/after train_end_pos (simulating purge_gap=0 where val starts at 240)
    df_mut = df.copy()
    for col in df_mut.select_dtypes(include=[np.number]).columns:
        df_mut.iloc[train_end_pos:, df_mut.columns.get_loc(col)] *= 1.85
    df_mut["target_5d_log_return"] = np.log(df_mut["target_close"].shift(-5) / df_mut["target_close"])

    har_clean = fit_har_gjr_volatility_stress(df, train_end_pos=train_end_pos, horizon=5)
    har_mut = fit_har_gjr_volatility_stress(df_mut, train_end_pos=train_end_pos, horizon=5)
    assert har_clean["enabled"] is True and har_mut["enabled"] is True
    np.testing.assert_allclose(har_clean["vol_coef"], har_mut["vol_coef"], atol=1e-12)
    assert har_clean["vol_intercept"] == pytest.approx(har_mut["vol_intercept"], abs=1e-12)

    tac_clean = fit_tactical_5d_engine(df, train_end_pos=train_end_pos, har_gjr_params=har_clean, horizon=5)
    tac_mut = fit_tactical_5d_engine(df_mut, train_end_pos=train_end_pos, har_gjr_params=har_mut, horizon=5)
    assert tac_clean["enabled"] is True and tac_mut["enabled"] is True
    assert tac_clean["invalidation_mult"] == pytest.approx(1.05, abs=1e-9)
    np.testing.assert_allclose(tac_clean["dir_coef"], tac_mut["dir_coef"], atol=1e-12)
    np.testing.assert_allclose(tac_clean["brk_coef"], tac_mut["brk_coef"], atol=1e-12)
    np.testing.assert_allclose(tac_clean["mfe_coef"], tac_mut["mfe_coef"], atol=1e-12)

    # Verify honest probabilistic expected_return_unconditional == clip(p_bull*cond_bull - p_bear*cond_bear)
    out = predict_tactical_5d(df, tac_clean, har_gjr_params=har_clean, positions=np.arange(245, 300, dtype=int))
    expected_uncond = np.clip(
        out["p_bull"] * out["cond_bull_ret"] - out["p_bear"] * out["cond_bear_ret"],
        -0.12,
        0.12,
    )
    np.testing.assert_allclose(out["expected_return_unconditional"], expected_uncond, atol=1e-12)

    # Disabled early returns consistently carry version == 8
    empty_res = fit_tactical_5d_engine(df.iloc[:0], train_end_pos=0, horizon=5)
    assert empty_res["enabled"] is False and empty_res["version"] == 8
    short_res = fit_tactical_5d_engine(df.iloc[:40], train_end_pos=40, horizon=5)
    assert short_res["enabled"] is False and short_res["version"] == 8


def test_tactical_5d_v7_legacy_compat_and_v8_vol_regime_zero_leakage() -> None:
    df = _synthetic_market_df(340, seed=67)
    train_end_pos = 250
    # Provide realized_vol_20d with clear low/high volatility regimes
    rng = np.random.default_rng(71)
    rv = np.concatenate([
        rng.uniform(0.008, 0.012, size=140),
        rng.uniform(0.020, 0.032, size=len(df) - 140),
    ])
    df["realized_vol_20d"] = rv
    df["HG=F_macro_equity_lead_1d"] = rng.normal(0.0, 0.015, size=len(df))
    df["HG=F_miner_copper_lead_5d"] = rng.normal(0.0, 0.025, size=len(df))
    df["HG=F_fx_copper_val_20d"] = rng.normal(0.0, 0.020, size=len(df))
    df["HG=F_clv_1d"] = rng.uniform(-1.0, 1.0, size=len(df))
    df["HG=F_metal_pl_spread_10d"] = rng.normal(0.0, 0.020, size=len(df))

    tac_v8 = fit_tactical_5d_engine(df, train_end_pos=train_end_pos, horizon=5)
    assert tac_v8["enabled"] is True
    assert tac_v8["version"] == 8
    assert tac_v8["vol_regime_enabled"] is True
    assert tac_v8["dir_features"] == ["z_dir", "z_phys"]
    assert tac_v8["exc_features"] == ["sqrt_sigma_5d", "sqrt_rv20_5d", "z_dir_sigma", "z_phys_sigma"]

    # Legacy v7 serialized params compatibility (with theta_z + linear sigma_5d/rv20_5d)
    legacy_v7 = json.loads(json.dumps(tac_v8))
    legacy_v7["version"] = 7
    legacy_v7["model_family"] = "tactical_5d_2pillar_rv20_v7_json"
    legacy_v7["dir_features"] = ["z_dir", "z_phys", "theta_z"]
    legacy_v7["dir_scaler_mean"] = list(legacy_v7["dir_scaler_mean"]) + [0.0]
    legacy_v7["dir_scaler_scale"] = list(legacy_v7["dir_scaler_scale"]) + [1.0]
    legacy_v7["dir_coef"] = list(legacy_v7["dir_coef"]) + [0.0]
    legacy_v7["exc_features"] = ["sigma_5d", "rv20_5d", "z_dir_sigma", "z_phys_sigma"]
    assert is_valid_tactical_5d_params(legacy_v7) is True
    out_v7 = predict_tactical_5d(df, legacy_v7, positions=np.arange(255, 300, dtype=int))
    assert np.all(np.isfinite(out_v7["p_bull"]))
    assert np.all(out_v7["mfe_5d"] > 0.0)

    # Strict mutant future-corruption test on v8 with vol_regime active
    df_mut = df.copy()
    for col in df_mut.select_dtypes(include=[np.number]).columns:
        df_mut.iloc[train_end_pos:, df_mut.columns.get_loc(col)] *= 2.15
    df_mut["target_5d_log_return"] = np.log(df_mut["target_close"].shift(-5) / df_mut["target_close"])

    tac_mut = fit_tactical_5d_engine(df_mut, train_end_pos=train_end_pos, horizon=5)
    assert tac_mut["vol_regime_enabled"] is True
    vr_clean = tac_v8["dir_linear_prior"]["vol_regime"]
    vr_mut = tac_mut["dir_linear_prior"]["vol_regime"]
    assert vr_clean["log_rv_median"] == vr_mut["log_rv_median"]
    assert vr_clean["log_rv_scale"] == vr_mut["log_rv_scale"]
    np.testing.assert_allclose(vr_clean["low"]["coef"], vr_mut["low"]["coef"], atol=0.0)
    np.testing.assert_allclose(vr_clean["high"]["coef"], vr_mut["high"]["coef"], atol=0.0)

    cut_pos = train_end_pos - 1
    out_clean = predict_tactical_5d(df, tac_v8, positions=np.arange(0, cut_pos + 1, dtype=int))
    out_mut = predict_tactical_5d(df_mut, tac_mut, positions=np.arange(0, cut_pos + 1, dtype=int))
    assert float(np.max(np.abs(out_clean["p_bull"] - out_mut["p_bull"]))) == 0.0
    assert float(np.max(np.abs(out_clean["mfe_5d"] - out_mut["mfe_5d"]))) == 0.0


def test_tft_backtest_runner_passes_tactical_skew_tilt_to_cqr() -> None:
    """Verify 4-path parity: TFTBacktestRunner wires tactical_5d skew_tilt into apply_weekly_cqr."""
    import inspect
    from backtest.runner import TFTBacktestRunner

    src = inspect.getsource(TFTBacktestRunner.run_backtest)
    assert "tactical_5d_params" in src
    assert "predict_tactical_5d" in src
    assert "skew_tilt=bt_skew_tilt" in src
