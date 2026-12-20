"""Unit tests for the 5D LT-style Directional Quantile Corridor."""

from __future__ import annotations

import pytest

from app.schemas import DirectionalCorridorBlock, WeeklyForecastBlock
from deep_learning.inference.predictor import _compute_directional_corridor


def test_bullish_corridor_slices_upper_quartile_and_never_straddles_zero():
    corridor = _compute_directional_corridor(
        weekly_ret=0.004,
        weekly_q10=-0.04,
        weekly_q25=-0.02,
        weekly_q75=0.028,
        weekly_q90=0.052,
        reference_price=5.0,
        tactical_5d={"stance": "BULLISH", "signal_active": True},
    )
    assert corridor is not None
    assert corridor["mode"] == "bull_target"
    assert corridor["zone_low_return"] == pytest.approx(0.016, abs=1e-6)
    assert corridor["zone_high_return"] == pytest.approx(0.028, abs=1e-6)
    assert corridor["zone_low_return"] > 0.0
    assert corridor["invalidation_return"] == pytest.approx(-0.02, abs=1e-6)
    assert corridor["zone_low_price"] == pytest.approx(5.08, abs=1e-4)
    assert corridor["zone_high_price"] == pytest.approx(5.14, abs=1e-4)
    assert corridor["invalidation_price"] == pytest.approx(4.90, abs=1e-4)
    parsed = DirectionalCorridorBlock(**corridor)
    assert parsed.mode == "bull_target"


def test_bearish_corridor_slices_lower_quartile_and_never_straddles_zero():
    corridor = _compute_directional_corridor(
        weekly_ret=-0.003,
        weekly_q10=-0.045,
        weekly_q25=-0.023,
        weekly_q75=0.021,
        weekly_q90=0.044,
        reference_price=6.0,
        tactical_5d={"stance": "BEARISH", "signal_active": True},
    )
    assert corridor is not None
    assert corridor["mode"] == "bear_target"
    assert corridor["zone_low_return"] == pytest.approx(-0.023, abs=1e-6)
    assert corridor["zone_high_return"] == pytest.approx(-0.013, abs=1e-6)
    assert corridor["zone_high_return"] < 0.0
    assert corridor["invalidation_return"] == pytest.approx(0.021, abs=1e-6)
    assert corridor["invalidation_price"] == pytest.approx(6.126, abs=1e-4)


def test_range_bound_returns_hold_zone_without_invalidation():
    corridor = _compute_directional_corridor(
        weekly_ret=0.001,
        weekly_q10=-0.04,
        weekly_q25=-0.02,
        weekly_q75=0.022,
        weekly_q90=0.042,
        reference_price=4.5,
        tactical_5d={"stance": "RANGE_BOUND", "signal_active": False},
    )
    assert corridor is not None
    assert corridor["mode"] == "hold_zone"
    assert corridor["zone_low_return"] == pytest.approx(-0.02, abs=1e-6)
    assert corridor["zone_high_return"] == pytest.approx(0.022, abs=1e-6)
    assert corridor["invalidation_return"] is None
    assert corridor["invalidation_price"] is None


def test_legacy_checkpoint_fallback_derives_q25_q75_from_q10_q90():
    corridor = _compute_directional_corridor(
        weekly_ret=0.002,
        weekly_q10=-0.038,
        weekly_q25=None,
        weekly_q75=None,
        weekly_q90=0.042,
        reference_price=5.0,
        tactical_5d={"stance": "BULLISH", "signal_active": True},
    )
    assert corridor is not None
    assert corridor["mode"] == "bull_target"
    expected_q75 = 0.002 + 0.526 * (0.042 - 0.002)
    assert corridor["zone_high_return"] == pytest.approx(expected_q75, abs=1e-5)
    assert corridor["zone_low_return"] == pytest.approx(0.5 * (0.002 + expected_q75), abs=1e-5)

    block = WeeklyForecastBlock(
        horizon="5D",
        expected_return=0.002,
        q10_return=-0.038,
        q90_return=0.042,
        directional_corridor=DirectionalCorridorBlock(**corridor),
    )
    assert block.directional_corridor is not None
    assert block.directional_corridor.mode == "bull_target"


def test_invalid_or_crossed_quantiles_return_none():
    assert (
        _compute_directional_corridor(
            weekly_ret=0.05,
            weekly_q10=0.01,
            weekly_q25=None,
            weekly_q75=None,
            weekly_q90=0.02,
            reference_price=5.0,
            tactical_5d={"stance": "BULLISH", "signal_active": True},
        )
        is None
    )
