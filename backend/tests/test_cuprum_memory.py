"""Tests for hybrid precomputed + cache-first rate-limited Cuprum explain-date engine."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import commentary as commentary_module
from app import cuprum_memory as cm
from app import main as main_module
from app.db import Base
from app.models import AICommentary, CuprumDateNote, NewsRaw, PriceBar
from app.settings import Settings


def _memory_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def _recent_weekday(days_back: int = 3):
    d = (datetime.now(timezone.utc) - timedelta(days=days_back)).date()
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _seed_bar_and_news(session, target_date):
    prev_date = target_date - timedelta(days=1)
    while prev_date.weekday() >= 5:
        prev_date -= timedelta(days=1)
    for dt_d, px, vol in [(prev_date, 5.00, 1000.0), (target_date, 5.18, 1800.0)]:
        session.add(
            PriceBar(
                symbol="HG=F",
                date=datetime(dt_d.year, dt_d.month, dt_d.day, 16, 0, tzinfo=timezone.utc),
                open=px * 0.99,
                high=px * 1.015,
                low=px * 0.985,
                close=px,
                volume=vol,
            )
        )
    session.add(
        NewsRaw(
            url_hash=f"hash-{target_date.isoformat()}",
            source="google_news",
            publisher="Reuters",
            title="Chile copper mine output drops sharply after outage - Reuters",
            url=f"https://example.com/{target_date.isoformat()}",
            published_at=datetime(target_date.year, target_date.month, target_date.day, 12, 0, tzinfo=timezone.utc),
            fetched_at=datetime(target_date.year, target_date.month, target_date.day, 12, 5, tzinfo=timezone.utc),
        )
    )
    session.commit()


def test_explain_date_hits_precomputed_commentary_without_llm(monkeypatch):
    cm.reset_rate_limit_state()
    Session = _memory_session_factory()
    session = Session()
    target = _recent_weekday(2).isoformat()

    session.add(
        AICommentary(
            symbol="HG=F",
            commentary="SYNTHESIS:\nSteady.\nThis is NOT financial advice.",
            ai_stance="BULLISH",
            generation_mode="ifm_k2",
            translations_json=json.dumps(
                {
                    "tr": {
                        "cuprum_daily": {
                            "memory_notes": {
                                target: "Önceden üretilmiş Şili arz kesintisi notu."
                            }
                        }
                    }
                },
                ensure_ascii=False,
            ),
        )
    )
    session.commit()

    called = False

    async def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("LLM should not be called on precomputed hit")

    monkeypatch.setattr(cm, "create_gemini_json_completion", fail_if_called)

    res = asyncio.run(
        cm.explain_cuprum_date(session, symbol="HG=F", target_date_str=target, locale="tr")
    )
    assert called is False
    assert res["source"] == "precomputed"
    assert res["cached"] is True
    assert res["note"] == "Önceden üretilmiş Şili arz kesintisi notu."


def test_explain_date_generates_via_gemini_35_persists_and_serves_db_cache(monkeypatch):
    cm.reset_rate_limit_state()
    Session = _memory_session_factory()
    session = Session()
    target_date = _recent_weekday(4)
    target = target_date.isoformat()
    _seed_bar_and_news(session, target_date)

    calls = []

    async def fake_gemini(system_prompt, user_prompt, **kwargs):
        calls.append((kwargs.get("model"), json.loads(user_prompt)))
        return json.dumps(
            {"note": "Şili madenindeki kesinti sonrası bakır %3,6 sıçradı."},
            ensure_ascii=False,
        ), {}

    monkeypatch.setattr(cm, "get_configured_gemini_key", lambda settings=None: "test-key")
    monkeypatch.setattr(cm, "get_configured_api_keys", lambda settings=None: [])
    monkeypatch.setattr(cm, "create_gemini_json_completion", fake_gemini)

    cfg = Settings(
        gemini_api_key="test-key",
        gemini_news_translation_model="gemini-3.5-flash-lite",
        gemini_news_translation_fallback_models="gemini-3.1-flash-lite,gemini-3-flash-preview",
    )

    first = asyncio.run(
        cm.explain_cuprum_date(
            session, symbol="HG=F", target_date_str=target, locale="tr", client_ip="1.2.3.4", settings=cfg
        )
    )
    assert first["source"] == "llm"
    assert first["cached"] is False
    assert first["model_name"] == "gemini:gemini-3.5-flash-lite"
    assert first["price_return_1d_pct"] == 3.6
    assert first["headline_count"] == 1
    assert len(calls) == 1
    assert calls[0][0] == "gemini-3.5-flash-lite"

    # Second request hits DB cache with zero LLM calls
    second = asyncio.run(
        cm.explain_cuprum_date(
            session, symbol="HG=F", target_date_str=target, locale="tr", client_ip="5.6.7.8", settings=cfg
        )
    )
    assert second["source"] == "db_cache"
    assert second["cached"] is True
    assert second["note"] == first["note"]
    assert len(calls) == 1
    assert session.query(CuprumDateNote).count() == 1


def test_explain_date_rate_limit_and_endpoint_validation(monkeypatch):
    cm.reset_rate_limit_state()
    Session = _memory_session_factory()
    session = Session()
    target_date = _recent_weekday(5)
    target = target_date.isoformat()
    _seed_bar_and_news(session, target_date)

    # Exhaust per-IP quota directly
    for _ in range(cm._IP_MAX_REQUESTS):
        assert cm._allow_llm_call("9.9.9.9") is True

    monkeypatch.setattr(cm, "get_configured_gemini_key", lambda settings=None: "test-key")
    monkeypatch.setattr(cm, "get_configured_api_keys", lambda settings=None: [])
    res = asyncio.run(
        cm.explain_cuprum_date(
            session, symbol="HG=F", target_date_str=target, locale="en", client_ip="9.9.9.9"
        )
    )
    assert res["source"] == "deterministic_fallback"
    assert res["rate_limited"] is True
    assert "3.60%" in res["note"]
    session.close()

    monkeypatch.setattr(main_module, "SessionLocal", Session)
    client = TestClient(main_module.app)
    future_date = (datetime.now(timezone.utc).date() + timedelta(days=10)).isoformat()
    bad = client.get(f"/api/cuprum/explain-date?date={future_date}&locale=tr")
    assert bad.status_code == 400


def test_build_tft_xai_prompt_block_omits_legacy_xgb_when_disabled():
    block = commentary_module._build_tft_xai_prompt_block(
        {"direction": "BULLISH", "risk_level": "MEDIUM"},
        {"horizon_label": "5-day cumulative log return (primary)"},
        has_legacy_xgb=False,
    )
    assert "XGBoost" not in block
    assert "Active primary horizon" in block
    assert "Never mention a retired next-day simple-return model" in block
