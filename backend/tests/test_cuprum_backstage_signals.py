"""Unit tests for the 6 backstage model-intelligence signals wired into Cuprum & commentary."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from app import commentary as commentary_module
from app.commentary import _build_long_term_prompt_block, _build_tft_xai_prompt_block
from deep_learning.calibration.hybrid import (
    VOL_REGIME_FEATURE,
    predict_causal_linear_prior,
    predict_causal_linear_prior_details,
)
from deep_learning.calibration.tactical_5d import (
    predict_latest_tactical_5d,
    predict_tactical_5d,
)
from deep_learning.inference import predictor as predictor_module


def _make_vol_regime_df_and_params() -> tuple[pd.DataFrame, dict]:
    dates = pd.bdate_range("2025-01-01", periods=3)
    df = pd.DataFrame(
        {
            "f_calm_1": [1.0, 2.0, 1.5],
            "f_calm_2": [0.5, -0.5, 0.2],
            "f_high_1": [-1.0, 1.5, -2.0],
            "f_high_2": [0.8, -1.2, 1.0],
            VOL_REGIME_FEATURE: [0.008, 0.012, 0.032],  # calm, median, high-vol
        },
        index=dates,
    )
    params = {
        "enabled": True,
        "features": ["f_calm_1", "f_calm_2"],
        "scaler_mean": [0.0, 0.0],
        "scaler_scale": [1.0, 1.0],
        "coef": [0.005, 0.003],
        "vol_regime": {
            "enabled": True,
            "vol_feature": VOL_REGIME_FEATURE,
            "log_rv_median": math.log(0.012),
            "log_rv_scale": 0.25,
            "low": {
                "features": ["f_calm_1", "f_calm_2"],
                "scaler_mean": [0.0, 0.0],
                "scaler_scale": [1.0, 1.0],
                "coef": [0.008, 0.004],
            },
            "high": {
                "features": ["f_high_1", "f_high_2"],
                "scaler_mean": [0.0, 0.0],
                "scaler_scale": [1.0, 1.0],
                "coef": [0.010, -0.006],
            },
        },
    }
    return df, params


def test_predict_causal_linear_prior_details_matches_scalar_and_exposes_branches() -> None:
    df, params = _make_vol_regime_df_and_params()
    idx = np.array([0, 1, 2], dtype=int)

    legacy = predict_causal_linear_prior(df, idx, params)
    details = predict_causal_linear_prior_details(df, idx, params)

    assert legacy is not None
    assert details is not None
    assert details["vol_regime_enabled"] is True
    assert np.allclose(legacy, details["blended"], atol=1e-12)
    assert np.allclose(
        (1.0 - details["gate_high_vol"]) * details["low_vol_return"]
        + details["gate_high_vol"] * details["high_vol_return"],
        details["blended"],
        atol=1e-12,
    )
    # Row 0 is calm (< 0.5), row 1 is median (~ 0.5), row 2 is elevated (> 0.5)
    assert details["gate_high_vol"][0] < 0.3
    assert abs(details["gate_high_vol"][1] - 0.5) < 1e-9
    assert details["gate_high_vol"][2] > 0.9
    assert details["low_vol_features"] == ["f_calm_1", "f_calm_2"]
    assert details["high_vol_features"] == ["f_high_1", "f_high_2"]

    # Static Ridge fallback returns vol_regime_enabled=False
    static_params = {k: v for k, v in params.items() if k != "vol_regime"}
    static_details = predict_causal_linear_prior_details(df, idx, static_params)
    static_legacy = predict_causal_linear_prior(df, idx, static_params)
    assert static_details is not None
    assert static_legacy is not None
    assert static_details["vol_regime_enabled"] is False
    assert np.allclose(static_details["blended"], static_legacy, atol=1e-12)

    # Empty / disabled fail-open
    assert predict_causal_linear_prior_details(df, idx, {"enabled": False}) is None
    empty = predict_causal_linear_prior_details(df, [], params)
    assert empty is not None and len(empty["blended"]) == 0


def test_tactical_5d_exports_z_dir_z_phys_and_pillar_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame(
        {
            "target_close": np.full(10, 5.0),
            "target_high": np.full(10, 5.05),
            "target_low": np.full(10, 4.95),
            "target_open": np.full(10, 5.0),
            "realized_vol_20d": np.full(10, 0.015),
        },
        index=pd.bdate_range("2026-01-01", periods=10),
    )
    base_params = {
        "enabled": True,
        "model_family": "tactical_5d_2pillar_rv20_v8_json",
        "physical_pillar_enabled": True,
        "brk_features": ["f0"],
        "dir_features": ["z_dir", "z_phys"],
        "exc_features": ["f0"],
        "brk_scaler_mean": [0.0],
        "brk_scaler_scale": [1.0],
        "brk_coef": [0.5],
        "brk_intercept": 0.0,
        "dir_scaler_mean": [0.0, 0.0],
        "dir_scaler_scale": [1.0, 1.0],
        "dir_coef": [0.6, 0.4],
        "dir_intercept": 0.0,
        "exc_scaler_mean": [0.0],
        "exc_scaler_scale": [1.0],
        "mfe_coef": [0.0],
        "mfe_intercept": 1.0,
        "mae_coef": [0.0],
        "mae_intercept": 1.0,
        "cond_bull_coef": [0.0],
        "cond_bull_intercept": 1.2,
        "cond_bear_coef": [0.0],
        "cond_bear_intercept": 1.3,
    }

    fake_state = {"z_dir": 0.85, "z_phys": -0.72}

    def _fake_build_matrices(*args, **kwargs):
        pos = kwargs.get("positions")
        n = len(pos) if pos is not None else len(df)
        x_brk = np.zeros((n, 1), dtype=np.float64)
        x_dir = np.tile(np.array([[fake_state["z_dir"], fake_state["z_phys"]]], dtype=np.float64), (n, 1))
        x_exc = np.zeros((n, 1), dtype=np.float64)
        return x_brk, x_dir, x_exc

    monkeypatch.setattr(
        "deep_learning.calibration.tactical_5d.is_valid_tactical_5d_params",
        lambda p: isinstance(p, dict) and bool(p.get("enabled")),
    )
    monkeypatch.setattr(
        "deep_learning.calibration.tactical_5d.build_tactical_5d_features",
        lambda *args, **kwargs: (np.zeros((len(df), 1)), ["f0"], np.full(len(df), 0.015)),
    )
    monkeypatch.setattr(
        "deep_learning.calibration.tactical_5d._resolve_causal_sigma_5d",
        lambda *args, **kwargs: np.full(len(kwargs.get("positions") or df), 0.03),
    )
    monkeypatch.setattr(
        "deep_learning.calibration.tactical_5d._build_compact_head_matrices",
        _fake_build_matrices,
    )

    arr_out = predict_tactical_5d(df, base_params, positions=[9])
    assert abs(float(arr_out["z_dir"][0]) - 0.85) < 1e-9
    assert abs(float(arr_out["z_phys"][0]) + 0.72) < 1e-9
    assert math.isfinite(float(arr_out["z_signal"][0]))

    latest = predict_latest_tactical_5d(df, base_params, reference_price=5.0)
    assert latest is not None
    assert latest["z_dir"] == 0.85
    assert latest["z_phys"] == -0.72
    assert latest["pillar_alignment"] == "CONFLICT_FIN_BULL_PHYS_BEAR"

    # Legacy v7 params without physical pillar enabled fail open to None
    legacy_params = dict(base_params, physical_pillar_enabled=False, dir_features=["z_dir"])
    legacy_params["dir_scaler_mean"] = [0.0]
    legacy_params["dir_scaler_scale"] = [1.0]
    legacy_params["dir_coef"] = [0.6]

    def _fake_legacy_matrices(*args, **kwargs):
        pos = kwargs.get("positions")
        n = len(pos) if pos is not None else len(df)
        return np.zeros((n, 1)), np.full((n, 1), 0.4), np.zeros((n, 1))

    monkeypatch.setattr(
        "deep_learning.calibration.tactical_5d._build_compact_head_matrices",
        _fake_legacy_matrices,
    )
    legacy_latest = predict_latest_tactical_5d(df, legacy_params, reference_price=5.0)
    assert legacy_latest is not None
    assert legacy_latest["z_dir"] == 0.4
    assert legacy_latest["z_phys"] is None
    assert legacy_latest["pillar_alignment"] is None

    # Empty positions return z_dir/z_phys/z_signal keys
    empty_out = predict_tactical_5d(df, base_params, positions=[])
    assert len(empty_out["z_dir"]) == 0
    assert len(empty_out["z_phys"]) == 0
    assert len(empty_out["z_signal"]) == 0


def test_generate_tft_analysis_report_propagates_model_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_diag = {
        "tft_raw_return": -0.0042,
        "ridge_return": 0.0061,
        "ridge_prior_type": "causal_linear_ridge",
        "hybrid_applied": True,
        "chronos_return": 0.0085,
        "chronos_applied": True,
        "weights": {"tft": 0.6, "ridge": 1.15, "chronos": 0.25},
        "vol_regime_gate": {
            "enabled": True,
            "gate_high_vol": 0.78,
            "gate_high_vol_pct": 78.0,
            "active_branch": "high_vol_mean_reversion",
            "low_vol_return": 0.011,
            "high_vol_return": -0.003,
            "blended_return": 0.0001,
            "branches_disagree": True,
        },
    }
    fake_pred = {
        "weekly_return": 0.0048,
        "weekly_return_q10_calibrated": -0.042,
        "weekly_return_q25_calibrated": -0.015,
        "weekly_return_q75_calibrated": 0.022,
        "weekly_return_q90_calibrated": 0.051,
        "predicted_return_median": 0.001,
        "volatility_estimate": 0.014,
        "reference_price": 5.5,
        "is_forecast_healthy": True,
        "model_diagnostics": fake_diag,
    }
    fake_predictor = MagicMock()
    fake_predictor.predict.return_value = dict(fake_pred)
    fake_predictor.get_model_metadata.return_value = {}
    fake_predictor.cfg = SimpleNamespace(
        forecast=SimpleNamespace(
            t1_direction_threshold=0.002,
            weekly_neutral_band=0.005,
            weekly_strong_band=0.015,
        )
    )
    monkeypatch.setattr(predictor_module, "get_tft_predictor", lambda: fake_predictor)

    report = predictor_module.generate_tft_analysis(session=None, symbol="HG=F")
    assert report["model_diagnostics"] == fake_diag
    assert report["weekly_forecast"]["model_diagnostics"] == fake_diag


def test_tft_xai_prompt_block_renders_backstage_signals_and_fails_open() -> None:
    tft_summary = {
        "primary_forecast_return": 0.0048,
        "primary_forecast_q10": -0.045,
        "primary_forecast_q90": 0.052,
        "direction": "NEUTRAL",
        "has_directional_edge": False,
        "risk_level": "MEDIUM",
        "volatility_stress": {
            "enabled": True,
            "regime": "ELEVATED",
            "har_vol5_pct": 4.46,
            "rv20_vol5_pct": 4.78,
            "vol_percentile": 76.2,
            "stress_ratio": 0.933,
            "shock_percentile": 10.9,
            "vol_surge_prob": 0.069,
            "risk_budget_mult": 0.85,
        },
        "tactical_5d": {
            "enabled": True,
            "stance": "RANGE_BOUND",
            "prob_bull": 0.25,
            "prob_range": 0.50,
            "prob_bear": 0.25,
            "mfe_5d_return": 0.035,
            "mae_5d_return": -0.038,
            "conditional_bull_return": 0.0408,
            "conditional_bear_return": -0.0502,
            "expected_return_unconditional": -0.0028,
            "z_dir": 0.72,
            "z_phys": -0.68,
            "pillar_alignment": "CONFLICT_FIN_BULL_PHYS_BEAR",
        },
        "model_diagnostics": {
            "tft_raw_return": -0.0045,
            "ridge_return": 0.0062,
            "ridge_prior_type": "causal_linear_ridge",
            "hybrid_applied": True,
            "chronos_return": 0.0091,
            "chronos_applied": True,
            "weights": {"tft": 0.6, "ridge": 1.15, "chronos": 0.25},
            "vol_regime_gate": {
                "enabled": True,
                "gate_high_vol": 0.76,
                "gate_high_vol_pct": 76.0,
                "active_branch": "high_vol_mean_reversion",
                "low_vol_return": 0.012,
                "high_vol_return": -0.003,
                "blended_return": 0.0006,
                "branches_disagree": True,
            },
        },
    }

    block = _build_tft_xai_prompt_block(tft_summary, tft_digest=None)
    assert "trailing 20D vol percentile 76.2%" in block
    assert "COOLING" in block
    assert "stress ratio 0.93x" in block
    assert "shock percentile 10.9%" in block
    assert "vol-surge probability 6.9%" in block
    assert "conditional bullish breakout +4.08%" in block
    assert "conditional bearish breakdown -5.02%" in block
    assert "probability-weighted unconditional expectation -0.28%" in block
    assert "sign divergence" in block
    assert "Financial/macro pressure score +0.72" in block
    assert "Physical LME Cash–3M spread & positioning score -0.68" in block
    assert "physical LME spread/positioning acts as a brake" in block
    assert "3-seed neural TFT (-0.45%)" in block
    assert "structural Ridge prior (+0.62%)" in block
    assert "Chronos-2 foundation model (+0.91%, weight 25%)" in block
    assert "divergence across model families" in block
    assert "76% toward high-volatility branch" in block
    assert "High-Volatility Mean-Reversion branch" in block
    assert "(branches disagree)" in block

    # Fail-open with minimal legacy summary missing new fields
    minimal_block = _build_tft_xai_prompt_block(
        {"primary_forecast_return": 0.01, "direction": "BULLISH"},
        tft_digest=None,
    )
    assert "Volatility-regime Ridge gate" not in minimal_block
    assert "Tactical 5D internal pillars" not in minimal_block
    assert "5-day model family views" not in minimal_block


def test_long_term_prompt_block_renders_scorecard_debate_and_invalidation() -> None:
    lt_summary = {
        "model_version": "lt_committee_v5",
        "as_of_date": "2026-12-18",
        "horizons": {
            "60D": {
                "stance": "NEUTRAL",
                "signal_active": False,
                "consensus_agreement": 0.62,
                "conviction": 0.17,
                "conviction_label": "LOW",
                "core_asymmetry_ratio": 2.19,
                "invalidation_trigger": "Wait for breakout outside $5.19–$5.81 or decisive shift in 10Y Real Yield 26W Change.",
                "model_components": {
                    "macro_ridge_return": 0.0365,
                    "theta_damped_return": 0.0106,
                    "lgbm_quantile_return": 0.0077,
                    "tabm_quantile_return": 0.0041,
                },
                "top_drivers": ["10Y Real Yield 26W Change"],
            }
        },
        "macro_scorecard": {
            "composite_score": -0.54,
            "composite_stance": "BEARISH",
            "pillars": [
                {
                    "key": "trend_structure",
                    "label": "Trend",
                    "score_pct": 8,
                    "stance": "BEARISH",
                    "metrics": [{"name": "200D Ratio", "formatted_value": "-6.1%", "signal": "BEARISH"}],
                },
                {
                    "key": "china_industrial_demand",
                    "label": "China Demand",
                    "score_pct": 16,
                    "stance": "BEARISH",
                    "metrics": [{"name": "GXC 13W", "formatted_value": "-4.2%", "signal": "BEARISH"}],
                },
                {
                    "key": "usd_macro",
                    "label": "USD & Macro",
                    "score_pct": 21,
                    "stance": "BEARISH",
                    "metrics": [],
                },
                {
                    "key": "cross_asset_confirmation",
                    "label": "Cross-Asset",
                    "score_pct": 34,
                    "stance": "BEARISH",
                    "metrics": [],
                },
                {
                    "key": "physical_positioning",
                    "label": "Physical & Positioning",
                    "score_pct": 37,
                    "stance": "BEARISH",
                    "metrics": [],
                },
            ],
        },
    }

    block = _build_long_term_prompt_block(lt_summary)
    assert "conviction LOW (0.17)" in block
    assert "core band skew 2.19x" in block
    assert "Committee debate (60D): Macro Ridge +3.6%, Damped Theta +1.1%, LightGBM +0.8%, TabM neural +0.4%." in block
    assert "Invalidation condition (60D): Wait for breakout outside $5.19–$5.81 or decisive shift in 10Y Real Yield 26W Change." in block
    assert "Structural 5-Pillar Macro Scorecard (composite BEARISH, score -0.54):" in block
    assert "• Trend: 8/100 (BEARISH) [key readings: 200D Ratio -6.1%]" in block
    assert "• China Demand: 16/100 (BEARISH) [key readings: GXC 13W -4.2%]" in block
    assert "• USD & Macro: 21/100 (BEARISH)" in block
    assert "• Cross-Asset: 34/100 (BEARISH)" in block
    assert "• Physical & Positioning: 37/100 (BEARISH)" in block

    # Also fail-open when macro_scorecard is missing or dict-keyed
    assert _build_long_term_prompt_block(None) == ""
    assert _build_long_term_prompt_block({"horizons": {}}) == ""


def test_user_prompt_fstring_builds_cleanly_with_backstage_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    async def _fake_completion(**kwargs):
        captured["prompt"] = kwargs["messages"][1]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"stance":"NEUTRAL","headline":"Copper pauses inside a cooling coil.",'
                            '"commentary":"RISKS (3 factors):\\n• Risk 1 at 5%.\\n'
                            'OPPORTUNITIES (3 factors):\\n• Opp 1 at 4%.\\n'
                            'SYNTHESIS:\\nQuiet.\\nBIAS ACKNOWLEDGMENT:\\nLimits apply.\\n'
                            'This is NOT financial advice."}'
                        )
                    }
                }
            ]
        }

    fake_settings = SimpleNamespace(
        ifm_api_key=None,
        ifm_api_keys="",
        openrouter_api_key="test-key",
        openrouter_api_keys="",
        openrouter_model="test/model",
        resolved_commentary_model="test/model",
        openrouter_fallback_models_list=[],
        openrouter_timeout_seconds=10.0,
        openrouter_max_retries=0,
        openrouter_rpm=60,
        openrouter_chain_deadline_seconds=15.0,
    )
    monkeypatch.setattr(commentary_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(commentary_module, "get_configured_ifm_key", lambda s: None)
    monkeypatch.setattr(commentary_module, "get_configured_api_keys", lambda s: ["test-key"])
    monkeypatch.setattr(commentary_module, "create_chat_completion", _fake_completion)

    result = asyncio.run(
        commentary_module._generate_commentary_and_stance(
            current_price=5.5,
            predicted_price=5.52,
            predicted_return=0.004,
            sentiment_index=0.0,
            sentiment_label="Neutral",
            top_influencers=[],
            news_count=10,
        )
    )
    assert result.generation_mode == "llm"
    assert "Backstage intelligence rule:" in captured["prompt"]
    assert "TFT-ASRO 5-DAY PRIMARY HORIZON & XAI FOCUS" not in captured["prompt"]
    assert "LONG-TERM STRUCTURAL COMMITTEE" not in captured["prompt"]


def test_parse_commentary_payload_normalizes_mood_and_cleans_memory_notes() -> None:
    import json

    raw_payload = json.dumps(
        {
            "stance": "BULLISH",
            "headline": "Copper hums higher as supply tightens across the coil.",
            "commentary": (
                "RISKS (3 factors):\n• Elevated vol lingers near 88% percentile.\n"
                "OPPORTUNITIES (3 factors):\n• Supply shock scores 0.77.\n"
                "SYNTHESIS:\nBalanced wire.\nBIAS ACKNOWLEDGMENT:\nLimits apply.\n"
                "This is NOT financial advice."
            ),
            "cuprum_daily": {
                "mood": "optimistic",
                "greeting": "Morning, watcher.",
                "memory_notes": {
                    "2026-11-30": (
                        "Price 1d -1.00%, range 2.3%, vol 1.0x; headlines Vale trims iron ore outlook. "
                        "Explanation: Market attention centered on miners pivoting toward copper after a sharp monthly swing, keeping the coils active."
                    ),
                    "2026-12-01": (
                        "Price +0.77%, range 2.0%, vol 0.7x; headlines Japanese smelters eyeing 2027 TC/RCs. "
                        "Explanation: " + ("Supply terms shifted sharply across Asian smelters while mine plans drew steady attention " * 5)
                    ),
                },
            },
        }
    )
    stance, _comm, daily = commentary_module._parse_commentary_payload(raw_payload)
    assert stance == "BULLISH"
    assert daily is not None
    assert daily["mood"] == "molten_bull"
    assert "2026-11-30" in daily["memory_notes"]
    note_1 = daily["memory_notes"]["2026-11-30"]
    assert "Price 1d" not in note_1
    assert "Explanation:" not in note_1
    assert note_1.startswith("Market attention centered on miners")
    assert len(note_1) <= 220

    note_2 = daily["memory_notes"]["2026-12-01"]
    assert "Explanation:" not in note_2
    assert len(note_2) <= 220
    assert note_2.endswith("…")

    # Completely unrecognized mood falls back to stance deterministically
    unknown_mood_payload = json.dumps(
        {
            "stance": "BEARISH",
            "headline": "Copper cools under a heavy green cloud today.",
            "commentary": "SYNTHESIS:\nCooler tone.\nThis is NOT financial advice.",
            "cuprum_daily": {
                "mood": "brooding_mystic",
                "greeting": "Watch the patina.",
            },
        }
    )
    _, _, daily_bear = commentary_module._parse_commentary_payload(unknown_mood_payload)
    assert daily_bear is not None
    assert daily_bear["mood"] == "patina_bear"

