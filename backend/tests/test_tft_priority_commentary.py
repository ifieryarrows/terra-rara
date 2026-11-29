"""The pet speaks from the news; the 5-day TFT view is primary, XGBoost diagnostic.

Product decision (2026-10-22): news changes daily, so the companion's stance and
mood follow the news regime. Driving it from the price direction would leave no
neutral pet at all, because the 5-day model is almost always mildly directional.
Where the same information exists in both models, TFT-ASRO wins and the XGBoost
next-day view is labelled as a diagnostic.
"""

import asyncio
from types import SimpleNamespace

import pytest

from app import commentary as commentary_module

XGB_DRIVER_LABEL = "US Dollar Index · Price vs. 20-day average"


def _tft_summary() -> dict:
    return {
        "primary_forecast_return": 0.01297,
        "primary_forecast_q10": -0.0275,
        "primary_forecast_q90": 0.0556,
        "direction": "BULLISH",
        "risk_level": "LOW",
        "reference_price_date": "2026-10-21",
    }


def _tft_explain() -> dict:
    return {
        "schema_version": 1,
        "symbol": "HG=F",
        "reference_price_date": "2026-10-21",
        "horizon": {"label": "5-day cumulative log return (primary)", "days": 5},
        "variable_selection": {
            "method": "vsn",
            "encoder": [
                {
                    "feature": "DX_Y_NYB_ret1",
                    "weight": 0.307,
                    "label": "US Dollar Index · 1-day price change",
                    "category": "Macro",
                    "recent": {
                        "basis": "5 sessions",
                        "kind": "pct",
                        "last_value": 99.1,
                        "change": 0.6,
                        "change_pct": 0.6,
                        "as_of": "2026-10-21",
                    },
                },
                {
                    "feature": "GXC_lag_ret1_1",
                    "weight": 0.091,
                    "label": "GXC · return lag 1 days",
                    "category": "ETF",
                },
            ],
            "decoder": [],
            "static": [],
        },
        "attention": {
            "method": "tft_attention",
            "top_days": [{"date": "2026-09-28", "weight": 0.029}],
            "window": {"start": "2026-08-20", "end": "2026-10-21", "days": 30},
        },
        "notes": "Model focus only; not causal.",
    }


def _fallback(
    tft: bool = True,
    sentiment_index: float = -0.0646,
    sentiment_label: str = "Neutral",
) -> str:
    return commentary_module._build_commentary_template_fallback(
        current_price=6.4815,
        baseline_price=6.5430,
        predicted_price=6.5497,
        predicted_return=0.0012,
        sentiment_index=sentiment_index,
        sentiment_label=sentiment_label,
        top_influencers=[
            {
                "feature": "DX_Y_NYB_price_sma_ratio",
                "label": XGB_DRIVER_LABEL,
                "importance": 0.081,
            }
        ],
        news_count=279,
        tft_explain=_tft_explain() if tft else None,
        tft_summary=_tft_summary() if tft else None,
    )


class TestStanceFollowsTheNews:
    def test_balanced_news_is_neutral_even_when_the_next_day_model_is_positive(self):
        # Production case: news -0.0646 (balanced), XGBoost +0.12% for tomorrow.
        assert (
            commentary_module._deterministic_stance_from_inputs(-0.0646, "Neutral")
            == "NEUTRAL"
        )

    def test_directional_news_sets_the_stance(self):
        assert (
            commentary_module._deterministic_stance_from_inputs(0.32, "Bullish")
            == "BULLISH"
        )
        assert (
            commentary_module._deterministic_stance_from_inputs(-0.32, "Bearish")
            == "BEARISH"
        )

    def test_label_is_optional_and_falls_back_to_the_shared_classification(self):
        assert commentary_module._deterministic_stance_from_inputs(-0.32) == "BEARISH"
        assert commentary_module._deterministic_stance_from_inputs(0.0) == "NEUTRAL"

    def test_legacy_positive_negative_labels_are_understood(self):
        assert (
            commentary_module._deterministic_stance_from_inputs(0.2, "Positive")
            == "BULLISH"
        )
        assert (
            commentary_module._deterministic_stance_from_inputs(-0.2, "Negative")
            == "BEARISH"
        )


class TestOpportunitiesLeadWithTft:
    def test_the_five_day_primary_is_the_first_opportunity(self):
        sections = commentary_module.parse_commentary_sections(_fallback(tft=True))

        assert len(sections["opportunities"]) == 3
        first = sections["opportunities"][0]
        assert first.startswith("5-day primary outlook (TFT-ASRO)")
        assert "+1.30%" in first
        assert "q10 -2.75%" in first
        assert "q90 +5.56%" in first

    def test_tft_encoder_focus_outranks_the_xgboost_drivers(self):
        text = _fallback(tft=True)

        assert "US Dollar Index · 1-day price change" in text
        assert XGB_DRIVER_LABEL not in text

    def test_the_xgboost_price_is_labelled_a_next_day_diagnostic(self):
        sections = commentary_module.parse_commentary_sections(_fallback(tft=True))
        joined = " ".join(sections["opportunities"])

        assert "Next-day diagnostic" in joined
        assert "$6.5497" in joined

    def test_without_a_tft_outlook_the_previous_ordering_is_kept(self):
        sections = commentary_module.parse_commentary_sections(_fallback(tft=False))
        joined = " ".join(sections["opportunities"])

        assert sections["opportunities"][0].startswith(
            "The model-derived price is $6.5497"
        )
        assert XGB_DRIVER_LABEL in joined
        assert "Next-day diagnostic" not in joined


class TestSummaryFollowsTheNews:
    def test_balanced_news_does_not_produce_a_directional_summary(self):
        sections = commentary_module.parse_commentary_sections(_fallback(tft=True))
        synthesis = sections["synthesis"].lower()

        assert "upside bias" not in synthesis
        assert "balanced" in synthesis

    def test_directional_news_states_the_lean(self):
        sections = commentary_module.parse_commentary_sections(
            _fallback(tft=True, sentiment_index=0.32, sentiment_label="Bullish")
        )

        assert "leans up" in sections["synthesis"].lower()


class TestPromptKeepsThePriority:
    def _prompt(self, monkeypatch) -> str:
        captured: dict = {}
        settings = SimpleNamespace(
            openrouter_api_key="test-key",
            resolved_commentary_model="test/model",
            openrouter_max_retries=1,
            openrouter_rpm=18,
            openrouter_fallback_models_list=[],
        )
        monkeypatch.setattr(commentary_module, "get_settings", lambda: settings)

        async def fake_openrouter(**kwargs):
            captured["prompt"] = kwargs["messages"][1]["content"]
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"stance":"NEUTRAL","commentary":"Summary: balanced."}'
                        }
                    }
                ]
            }

        monkeypatch.setattr(
            commentary_module, "create_chat_completion", fake_openrouter
        )

        asyncio.run(
            commentary_module._generate_commentary_and_stance(
                current_price=6.4815,
                predicted_price=6.5497,
                predicted_return=0.0012,
                sentiment_index=-0.0646,
                sentiment_label="Neutral",
                top_influencers=[],
                news_count=279,
                tft_explain=_tft_explain(),
                tft_summary=_tft_summary(),
            )
        )
        return captured["prompt"]

    def test_the_stance_rule_is_news_driven(self, monkeypatch):
        prompt = self._prompt(monkeypatch)

        assert "Derive the stance from the news sentiment regime" in prompt
        assert "never the stance" in prompt

    def test_xgboost_drivers_are_flagged_as_diagnostic(self, monkeypatch):
        prompt = self._prompt(monkeypatch)

        assert "Next-day XGBoost drivers (diagnostic" in prompt
        assert "TFT-ASRO focus takes priority" in prompt


class TestStanceIsDerivedNotNegotiated:
    """The LLM writes the prose; the news regime owns the stance.

    Prompt rules alone cannot guarantee the model's answer, and a stance that
    disagrees with the label rendered next to the same sentiment index would
    put the pet in a mood the dashboard contradicts.
    """

    def _run(
        self,
        monkeypatch,
        *,
        llm_stance: str,
        sentiment_index: float,
        sentiment_label: str,
    ):
        captured: dict = {}
        settings = SimpleNamespace(
            openrouter_api_key="test-key",
            resolved_commentary_model="test/model",
            openrouter_max_retries=1,
            openrouter_rpm=18,
            openrouter_fallback_models_list=[],
        )
        monkeypatch.setattr(commentary_module, "get_settings", lambda: settings)

        async def fake_openrouter(**kwargs):
            captured["prompt"] = kwargs["messages"][1]["content"]
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"stance":"' + llm_stance + '",'
                                '"commentary":"Summary: model prose."}'
                            )
                        }
                    }
                ]
            }

        monkeypatch.setattr(
            commentary_module, "create_chat_completion", fake_openrouter
        )

        result = asyncio.run(
            commentary_module._generate_commentary_and_stance(
                current_price=6.4815,
                predicted_price=6.5497,
                predicted_return=0.0012,
                sentiment_index=sentiment_index,
                sentiment_label=sentiment_label,
                top_influencers=[],
                news_count=279,
                tft_explain=_tft_explain(),
                tft_summary=_tft_summary(),
            )
        )
        return result, captured["prompt"]

    def test_the_llm_cannot_turn_balanced_news_bullish(self, monkeypatch):
        result, _ = self._run(
            monkeypatch,
            llm_stance="BULLISH",
            sentiment_index=-0.0646,
            sentiment_label="Neutral",
        )

        assert result.generation_mode == "llm"
        assert result.stance == "NEUTRAL"

    def test_the_llm_cannot_override_bearish_news(self, monkeypatch):
        result, _ = self._run(
            monkeypatch,
            llm_stance="BULLISH",
            sentiment_index=-0.40,
            sentiment_label="Bearish",
        )

        assert result.stance == "BEARISH"

    def test_the_prompt_states_the_stance_the_run_will_publish(self, monkeypatch):
        _, prompt = self._run(
            monkeypatch,
            llm_stance="NEUTRAL",
            sentiment_index=-0.0646,
            sentiment_label="Neutral",
        )

        assert "Stance for this run is fixed at NEUTRAL" in prompt
        assert "Do not contradict it" in prompt


class TestHonestLowSignalAndVolatilityFraming:
    def test_neutral_5d_primary_line_avoids_inventing_bias_and_reports_swing(self):
        line = commentary_module._build_tft_primary_line(
            {
                "primary_forecast_return": 0.0018,
                "primary_forecast_q10": -0.031,
                "primary_forecast_q90": 0.035,
                "direction": "NEUTRAL",
                "has_directional_edge": False,
                "risk_level": "MEDIUM",
                "volatility_stress": {
                    "enabled": True,
                    "regime": "ELEVATED",
                    "stress_ratio": 1.28,
                    "har_vol5_pct": 3.2,
                    "risk_budget_mult": 0.85,
                },
            }
        )
        assert line is not None
        assert line.startswith("5-day primary outlook (TFT-ASRO): no directional edge (range-bound)")
        assert "±3.2%" in line
        assert "risk budget 0.85x" in line

    def test_tft_xai_prompt_block_enforces_honesty_rule_and_vol_budget(self):
        block = commentary_module._build_tft_xai_prompt_block(
            {
                "primary_forecast_return": 0.0015,
                "primary_forecast_q10": -0.029,
                "primary_forecast_q90": 0.033,
                "direction": "NEUTRAL",
                "has_directional_edge": False,
                "risk_level": "MEDIUM",
                "volatility_stress": {
                    "enabled": True,
                    "regime": "HIGH_STRESS",
                    "har_vol5_pct": 4.9,
                    "risk_budget_mult": 0.70,
                },
            },
            None,
        )
        assert "Directional honesty rule" in block
        assert "Presentation rule" in block
        assert "Volatility & risk budget" in block
        assert "4.9%" in block
        assert "0.70x" in block

    def test_tft_primary_line_distinguishes_slight_tilt_vs_strong_bias(self):
        slight = commentary_module._build_tft_primary_line(
            {
                "primary_forecast_return": 0.0042,
                "direction": "BULLISH",
                "signal_state": "SLIGHT_BULLISH",
                "has_directional_edge": True,
                "risk_level": "MEDIUM",
            }
        )
        strong = commentary_module._build_tft_primary_line(
            {
                "primary_forecast_return": 0.0120,
                "direction": "BEARISH",
                "signal_state": "STRONG_BEARISH",
                "has_directional_edge": True,
                "risk_level": "HIGH",
            }
        )
        assert slight is not None and "bullish tilt" in slight
        assert strong is not None and "bearish bias" in strong

    def test_generate_tft_analysis_calibrates_030_threshold_and_signal_states(self, monkeypatch):
        from deep_learning.config import get_tft_config
        from deep_learning.inference import predictor as pred_mod

        cfg = get_tft_config()
        assert cfg.forecast.weekly_direction_threshold == pytest.approx(0.003)
        assert cfg.forecast.weekly_strong_direction_threshold == pytest.approx(0.0085)

        def _run_case(weekly_ret: float) -> dict:
            fake_pred = {
                "weekly_return": weekly_ret,
                "predicted_return_median": weekly_ret / 5.0,
                "volatility_estimate": 0.014,
                "weekly_return_q10_calibrated": -0.035,
                "weekly_return_q90_calibrated": 0.040,
                "is_forecast_healthy": True,
                "is_stale": False,
                "baseline_staleness_days": 0,
            }

            class _FakePredictor:
                def __init__(self):
                    self.cfg = cfg

                def predict(self, *_a, **_k):
                    return dict(fake_pred)

                def get_model_metadata(self, *_a, **_k):
                    return None

            monkeypatch.setattr(pred_mod, "get_tft_predictor", lambda: _FakePredictor())
            return pred_mod.generate_tft_analysis(session=None)

        no_edge = _run_case(0.0022)
        assert no_edge["direction"] == "NEUTRAL"
        assert no_edge["signal_state"] == "NO_EDGE"
        assert no_edge["has_directional_edge"] is False
        assert no_edge["neutral_band_pct"] == pytest.approx(0.3)

        slight_bull = _run_case(0.0042)
        assert slight_bull["direction"] == "BULLISH"
        assert slight_bull["signal_state"] == "SLIGHT_BULLISH"
        assert slight_bull["has_directional_edge"] is True

        strong_bear = _run_case(-0.0110)
        assert strong_bear["direction"] == "BEARISH"
        assert strong_bear["signal_state"] == "STRONG_BEARISH"
        assert strong_bear["has_directional_edge"] is True

    def test_generate_tft_analysis_adapts_band_for_attenuated_high_da_model_and_computes_skew(self, monkeypatch):
        from deep_learning.config import get_tft_config
        from deep_learning.inference import predictor as pred_mod

        cfg = get_tft_config()

        def _run(weekly_ret: float, q10: float, q90: float, meta: dict | None) -> dict:
            fake_pred = {
                "weekly_return": weekly_ret,
                "predicted_return_median": weekly_ret / 5.0,
                "volatility_estimate": 0.016,
                "weekly_return_q10_calibrated": q10,
                "weekly_return_q90_calibrated": q90,
                "is_forecast_healthy": True,
                "is_stale": False,
                "baseline_staleness_days": 0,
            }

            class _FakePredictor:
                def __init__(self):
                    self.cfg = cfg

                def predict(self, *_a, **_k):
                    return dict(fake_pred)

                def get_model_metadata(self, *_a, **_k):
                    return meta

            monkeypatch.setattr(pred_mod, "get_tft_predictor", lambda: _FakePredictor())
            return pred_mod.generate_tft_analysis(session=None)

        high_da_meta = {
            "metrics": {
                "weekly_magnitude_ratio": 0.193,
                "weekly_directional_accuracy": 0.621,
            }
        }
        # -0.18% exceeds the adaptive 0.12% noise floor on an attenuated 62.1%-DA blend
        tilt = _run(-0.0018, -0.082, 0.083, high_da_meta)
        assert tilt["neutral_band_pct"] == pytest.approx(0.12)
        assert tilt["direction"] == "BEARISH"
        assert tilt["signal_state"] == "SLIGHT_BEARISH"
        assert tilt["has_directional_edge"] is True
        assert tilt["cone_skew_ratio"] == pytest.approx(1.01)
        assert tilt["cone_skew_label"] == "BALANCED"

        # Near-zero return still stays inside the 0.12% floor
        flat = _run(-0.0005, -0.039, 0.060, high_da_meta)
        assert flat["direction"] == "NEUTRAL"
        assert flat["signal_state"] == "NO_EDGE"
        assert flat["cone_skew_ratio"] == pytest.approx(1.54)
        assert flat["cone_skew_label"] == "UPSIDE_SKEW"

        # +0.76% exceeds adaptive strong threshold (0.40%) -> STRONG_BULLISH
        strong = _run(0.0076, -0.060, 0.035, high_da_meta)
        assert strong["direction"] == "BULLISH"
        assert strong["signal_state"] == "STRONG_BULLISH"
        assert strong["cone_skew_ratio"] == pytest.approx(0.58)
        assert strong["cone_skew_label"] == "DOWNSIDE_SKEW"

        # Low-DA model does NOT relax the conservative 0.30% band
        low_da_meta = {
            "metrics": {
                "weekly_magnitude_ratio": 0.193,
                "weekly_directional_accuracy": 0.48,
            }
        }
        conservative = _run(-0.0018, -0.04, 0.04, low_da_meta)
        assert conservative["neutral_band_pct"] == pytest.approx(0.30)
        assert conservative["direction"] == "NEUTRAL"
        assert conservative["signal_state"] == "NO_EDGE"
