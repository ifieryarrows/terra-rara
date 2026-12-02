"""Tests for TFT prediction output formatting."""

import numpy as np

from deep_learning.models.tft_copper import format_prediction


def test_format_prediction_sorts_crossed_quantiles_and_flags_audit_fields():
    raw = np.array([
        [0.0002, -0.0215, -0.0140, 0.0459, 0.0050, 0.0057, 0.0171],
    ])

    result = format_prediction(raw, baseline_price=6.12)

    quantiles = list(result["quantiles"].values())
    raw_quantiles = list(result["raw_quantiles"].values())

    assert result["quantile_crossing_detected"] is True
    assert result["raw_quantile_crossing_rate"] > 0.0
    assert result["quantile_crossing_rate"] == 0.0
    assert result["ordered_quantile_crossing_rate"] == 0.0
    assert result["public_quantile_crossing_rate"] == 0.0
    assert result["anomaly_detected"] is True
    assert quantiles == sorted(quantiles)
    assert raw_quantiles != quantiles
    assert result["confidence_band_96"][0] <= result["predicted_price_median"]
    assert result["predicted_price_median"] <= result["confidence_band_96"][1]


def test_format_prediction_keeps_monotonic_quantiles_unflagged():
    raw = np.array([
        [-0.04, -0.02, -0.01, 0.00, 0.01, 0.02, 0.04],
    ])

    result = format_prediction(raw, baseline_price=6.12)

    assert result["quantile_crossing_detected"] is False
    assert result["quantile_crossing_rate"] == 0.0
    assert result["raw_quantile_crossing_rate"] == 0.0
    assert result["anomaly_detected"] is False


def test_format_prediction_uses_log_return_price_conversion():
    raw = np.tile(np.array([[0.005, 0.008, 0.009, 0.01, 0.011, 0.012, 0.015]]), (5, 1))
    result = format_prediction(raw, baseline_price=100.0)
    assert np.isclose(result["weekly_log_return"], 0.05)
    assert np.isclose(result["weekly_price"], 100.0 * np.exp(0.05))
    assert np.isclose(result["weekly_return"], np.exp(0.05) - 1.0)
    assert result["return_basis"] == "daily_log_return_path"


def test_format_prediction_calibrated_interval_widens_without_moving_weekly_median():
    raw = np.tile(np.array([[-0.020, -0.010, -0.005, 0.004, 0.005, 0.010, 0.020]]), (5, 1))
    base = format_prediction(raw, baseline_price=100.0, conformal_adjustment=0.0)
    widened = format_prediction(raw, baseline_price=100.0, conformal_adjustment=0.030)

    assert widened["weekly_log_return"] == base["weekly_log_return"]
    assert widened["weekly_log_return_q10_calibrated"] < base["weekly_log_return_q10_calibrated"]
    assert widened["weekly_log_return_q90_calibrated"] > base["weekly_log_return_q90_calibrated"]
    assert widened["weekly_interval_calibrated"] is True
    assert widened["public_quantile_crossing_rate"] == 0.0
    assert np.isclose(
        widened["daily_forecasts"][-1]["price_q10"],
        100.0 * np.exp(widened["weekly_log_return_q10_calibrated"]),
    )
    assert np.isclose(
        widened["daily_forecasts"][-1]["price_q90"],
        100.0 * np.exp(widened["weekly_log_return_q90_calibrated"]),
    )


def test_format_prediction_clips_negative_anomaly_before_monotonic_and_preserves_ordered():
    # Extreme negative median must clip before monotonic gaps so zero crossings occur
    raw_anomalous = np.array([[-1.0, -0.5, -0.2, -0.25, -0.2, -0.5, -1.0]])
    res_raw = format_prediction(raw_anomalous, baseline_price=100.0)
    vals_raw = list(res_raw["quantiles_log"].values())
    assert res_raw["anomaly_detected"] is True
    assert res_raw["quantile_crossing_rate"] == 0.0
    assert vals_raw == sorted(vals_raw)
    assert res_raw["quantiles_log"]["q0.50"] == -0.12

    # already_ordered=True preserves spreads exactly (no double softplus) and shifts vector cohesively
    ordered_in = np.tile(np.array([[-0.03, -0.02, -0.01, 0.005, 0.015, 0.025, 0.035]]), (5, 1))
    res_ord = format_prediction(ordered_in, baseline_price=100.0, already_ordered=True)
    assert np.isclose(res_ord["predicted_log_return_q10"], -0.02)
    assert np.isclose(res_ord["predicted_log_return_q90"], 0.025)

    ordered_anom = np.array([[-0.30, -0.28, -0.26, -0.25, -0.24, -0.22, -0.20]])
    res_shifted = format_prediction(ordered_anom, baseline_price=100.0, already_ordered=True)
    vals_shifted = list(res_shifted["quantiles_log"].values())
    assert vals_shifted == sorted(vals_shifted)
    assert np.isclose(res_shifted["quantiles_log"]["q0.50"], -0.12)
    assert np.isclose(res_shifted["quantiles_log"]["q0.90"] - res_shifted["quantiles_log"]["q0.10"], 0.06)


def test_format_prediction_propagates_cqr_and_skew_smoothly_across_all_days():
    """Calibrated CQR half-widths and asymmetric skew must expand smoothly across Days 1..5
    without a Day-4 -> Day-5 trumpet jump, and emit strictly ordered price_q25/price_q75."""
    daily_path = np.tile(np.array([[-0.018, -0.010, -0.005, 0.0005, 0.005, 0.010, 0.018]]), (5, 1))
    cqr_params = {
        "cqr_enabled": True,
        "method": "asymmetric_cqr_vol_normalized",
        "k_80": 1.35,
        "k_96": 1.45,
        "k_80_lo": 1.25,
        "k_80_hi": 1.45,
        "k_96_lo": 1.35,
        "k_96_hi": 1.55,
        "skew_tilt_enabled": True,
        "median_val_vol": 0.018,
        "vol_normalized": True,
        "base_vol_power": 0.50,
        "prior_vol_power": 0.80,
        "prior_blend_lambda": 0.50,
        "prior_student_t_df": 5.5,
        "vol_clip_low": 0.50,
        "vol_clip_high": 2.60,
        "overlap_horizon": 5,
    }
    res_bull = format_prediction(
        daily_path,
        baseline_price=5.50,
        weekly_cqr_params=cqr_params,
        realized_vol=0.022,
        skew_tilt=0.35,
        already_ordered=True,
    )
    res_bear = format_prediction(
        daily_path,
        baseline_price=5.50,
        weekly_cqr_params=cqr_params,
        realized_vol=0.022,
        skew_tilt=-0.35,
        already_ordered=True,
    )

    dfs = res_bull["daily_forecasts"]
    assert len(dfs) == 5
    hi_log_hw = []
    lo_log_hw = []
    for d_idx, row in enumerate(dfs):
        # Strictly non-crossing 7-quantile envelope on every day
        ordered = [
            row["price_q02"],
            row["price_q10"],
            row["price_q25"],
            row["price_median"],
            row["price_q75"],
            row["price_q90"],
            row["price_q98"],
        ]
        assert all(v is not None for v in ordered)
        assert all(ordered[i] < ordered[i + 1] for i in range(len(ordered) - 1))
        hi_log_hw.append(np.log(row["price_q90"] / row["price_median"]))
        lo_log_hw.append(np.log(row["price_median"] / row["price_q10"]))
        # Asymmetric skew propagates on every day (not only Day 5)
        bear_row = res_bear["daily_forecasts"][d_idx]
        bull_asym = np.log(row["price_q90"] / row["price_median"]) / np.log(row["price_median"] / row["price_q10"])
        bear_asym = np.log(bear_row["price_q90"] / bear_row["price_median"]) / np.log(
            bear_row["price_median"] / bear_row["price_q10"]
        )
        assert bull_asym > bear_asym

    # Concave sqrt(t) fan expansion: day-over-day increments must strictly decrease (no Day-5 trumpet flare)
    hi_steps = np.diff(hi_log_hw)
    lo_steps = np.diff(lo_log_hw)
    assert np.all(hi_steps > 0.0)
    assert np.all(lo_steps > 0.0)
    assert hi_steps[-1] < hi_steps[-2] < hi_steps[0]
    assert lo_steps[-1] < lo_steps[-2] < lo_steps[0]

    # Exact terminal CQR parity on Day 5
    assert np.isclose(
        dfs[-1]["price_q10"],
        5.50 * np.exp(res_bull["weekly_log_return_q10_calibrated"]),
        atol=1e-12,
    )
    assert np.isclose(
        dfs[-1]["price_q90"],
        5.50 * np.exp(res_bull["weekly_log_return_q90_calibrated"]),
        atol=1e-12,
    )

