"""Unit tests for optional Cuprum memory_notes sanitization in commentary parsing."""

from __future__ import annotations

import json

from app.commentary import _parse_commentary_payload


def test_memory_notes_keeps_valid_iso_dates_and_caps_entries():
    payload = {
        "stance": "BULLISH",
        "headline": "Tightening warehouse balances lifted copper wires this week.",
        "commentary": "RISKS:\n• USD bounce.\n\nOPPORTUNITIES:\n• Tight stocks.\n\nSYNTHESIS:\nBalanced tilt.",
        "cuprum_daily": {
            "mood": "molten_bull",
            "greeting": "Forge feels warm today.",
            "drivers_reply": "Dollar drift and copper momentum hold the heaviest coils today.",
            "outlook_reply": "Range remains constructive as long as physical spreads stay firm.",
            "worry_reply": "Keep risk modest when volatility widens around headlines.",
            "board_read_reply": "Wire tension leans gently upward without panic.",
            "memory_notes": {
                "2026-11-12": "Tariff headlines shook the coil and forced a sharp downside repricing.",
                "bad-date": "This key must be dropped cleanly by validation.",
                "2026-11-18": "too short",
                "2026-11-19": "Physical buyers stepped in as warehouse withdrawals slowed selling pressure.",
                "2026-11-20": "Dollar pullback gave smelters and miners breathing room into settlement.",
                "2026-11-23": "Thin liquidity amplified the late-session rebound off weekly lows.",
                "2026-11-24": "China stimulus chatter lifted cross-asset metals sentiment together.",
                "2026-11-25": "Sixth entry should be ignored because of the five-entry cap.",
            },
        },
    }
    stance, commentary, cuprum_daily = _parse_commentary_payload(json.dumps(payload))
    assert stance == "BULLISH"
    assert cuprum_daily is not None
    notes = cuprum_daily["memory_notes"]
    assert "bad-date" not in notes
    assert "2026-11-18" not in notes
    assert "2026-11-25" not in notes
    assert list(notes.keys()) == [
        "2026-11-12",
        "2026-11-19",
        "2026-11-20",
        "2026-11-23",
        "2026-11-24",
    ]
    assert "CUPRUM DIALOGUE:" in commentary


def test_memory_notes_omitted_fails_open():
    payload = {
        "stance": "NEUTRAL",
        "headline": "Quiet range holds across COMEX copper contracts today.",
        "commentary": "SYNTHESIS:\nQuiet session.",
        "cuprum_daily": {
            "mood": "tempered_neutral",
            "greeting": "Quiet morning in the forge.",
            "drivers_reply": "No single coil dominates the board right now.",
        },
    }
    _, _, cuprum_daily = _parse_commentary_payload(json.dumps(payload))
    assert cuprum_daily is not None
    assert "memory_notes" not in cuprum_daily


def test_build_memory_anchor_context_and_prompt_enrichment():
    from datetime import datetime, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.commentary import _build_tft_xai_prompt_block, build_memory_anchor_context
    from app.models import Base, NewsRaw, PriceBar

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        session.add_all(
            [
                PriceBar(
                    symbol="HG=F",
                    date=datetime(2026, 12, 10, tzinfo=timezone.utc),
                    open=5.0,
                    high=5.08,
                    low=4.95,
                    close=5.00,
                    volume=1000.0,
                ),
                PriceBar(
                    symbol="HG=F",
                    date=datetime(2026, 12, 11, tzinfo=timezone.utc),
                    open=5.00,
                    high=5.20,
                    low=4.99,
                    close=5.12,
                    volume=1800.0,
                ),
                NewsRaw(
                    title="Freeport flags Grasberg disruption",
                    source="google_news",
                    published_at=datetime(2026, 12, 11, 14, 0, tzinfo=timezone.utc),
                ),
                NewsRaw(
                    title="LME copper stocks drop 4%",
                    source="newsapi",
                    published_at=datetime(2026, 12, 12, 6, 0, tzinfo=timezone.utc),
                ),
            ]
        )
        session.commit()

        explain = {
            "attention": {
                "top_days": [{"date": "2026-12-11", "weight": 0.28}],
                "series": [{"date": "2026-12-11", "weight": 0.28}],
            }
        }
        ctx = build_memory_anchor_context(session, "HG=F", explain)
        assert "2026-12-11" in ctx
        assert ctx["2026-12-11"]["return_1d_pct"] == 2.4
        assert ctx["2026-12-11"]["vol_ratio"] == 1.8
        assert "Freeport flags Grasberg disruption" in ctx["2026-12-11"]["headlines"]

        block = _build_tft_xai_prompt_block(
            None,
            {"memory_anchors": [{"date": "2026-12-11", "weight_pct": 28.0}]},
            memory_anchor_context=ctx,
        )
        assert "1d +2.40%" in block
        assert "vol 1.8x" in block
        assert "Freeport flags Grasberg disruption" in block
        assert _build_tft_xai_prompt_block(
            None, {"memory_anchors": [{"date": "2026-12-11", "weight_pct": 28.0}]}
        ).endswith("2026-12-11 — 28.0%")
    finally:
        session.close()


def test_commentary_prompt_enforces_concise_quant_risk_opportunity_bullets(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from app import commentary as commentary_module

    captured: dict[str, str] = {}

    async def fake_completion(**kwargs):
        captured["prompt"] = kwargs["messages"][-1]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "stance": "NEUTRAL",
                                "headline": "Copper holds steady in balanced trade.",
                                "commentary": "RISKS:\n• USD +0.8% pressures margins.\n\nOPPORTUNITIES:\n• Stocks down 4% tighten balance.\n\nSYNTHESIS:\nRange-bound.\n\nBIAS ACKNOWLEDGMENT:\nSmall sample.",
                                "cuprum_daily": {"mood": "tempered_neutral", "greeting": "Quiet forge."},
                            }
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(
        commentary_module,
        "get_settings",
        lambda: SimpleNamespace(
            openrouter_api_key="k",
            resolved_commentary_model="test/model",
            openrouter_max_retries=1,
            openrouter_rpm=10,
            openrouter_fallback_models_list=[],
        ),
    )
    monkeypatch.setattr(commentary_module, "create_chat_completion", fake_completion)

    asyncio.run(
        commentary_module._generate_commentary_and_stance(
            current_price=5.2,
            predicted_price=5.25,
            predicted_return=0.01,
            sentiment_index=0.0,
            sentiment_label="Neutral",
            top_influencers=[],
            news_count=5,
        )
    )
    assert "Max 12–15 words" in captured["prompt"]
    assert "observable metric" in captured["prompt"]
    assert "never invent events not listed above" in captured["prompt"]
    assert "Hard persona separation" in captured["prompt"]
    assert "max 95 chars" in captured["prompt"]
    assert "3–4 crisp, substantive institutional English sentences" in captured["prompt"]
    assert "STRICTLY for `cuprum_daily`" in captured["prompt"]


def test_build_memory_anchor_context_computes_5d_and_sma20():
    from datetime import date, datetime, timedelta, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.commentary import _build_tft_xai_prompt_block, build_memory_anchor_context
    from app.models import Base, PriceBar

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        dates = []
        d = date(2026, 12, 16)
        while len(dates) < 22:
            if d.weekday() < 5:
                dates.append(d)
            d -= timedelta(days=1)
        dates.reverse()
        bars = [
            PriceBar(
                symbol="HG=F",
                date=datetime(dt_d.year, dt_d.month, dt_d.day, tzinfo=timezone.utc),
                open=round(4.80 + i * 0.02, 4),
                high=round(4.85 + i * 0.02, 4),
                low=round(4.75 + i * 0.02, 4),
                close=round(4.80 + i * 0.02, 4),
                volume=1000.0,
            )
            for i, dt_d in enumerate(dates[:-1])
        ]
        bars.append(
            PriceBar(
                symbol="HG=F",
                date=datetime(dates[-1].year, dates[-1].month, dates[-1].day, tzinfo=timezone.utc),
                open=5.20,
                high=5.22,
                low=5.15,
                close=round(5.20 * 0.996, 4),
                volume=1500.0,
            )
        )
        session.add_all(bars)
        session.commit()

        anchor = dates[-1].isoformat()
        explain = {
            "attention": {
                "top_days": [{"date": anchor, "weight": 0.25}],
                "series": [{"date": anchor, "weight": 0.25}],
            }
        }
        ctx = build_memory_anchor_context(session, "HG=F", explain)
        assert anchor in ctx
        assert ctx[anchor]["return_1d_pct"] == -0.4
        assert ctx[anchor]["return_5d_pct"] > 0
        assert ctx[anchor]["dist_sma20_pct"] > 0

        block = _build_tft_xai_prompt_block(
            None,
            {"memory_anchors": [{"date": anchor, "weight_pct": 25.0}]},
            memory_anchor_context=ctx,
        )
        assert "5d +" in block
        assert "vs SMA20 +" in block
        assert "1d -0.40%" in block
    finally:
        session.close()
