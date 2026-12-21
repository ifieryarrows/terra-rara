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


def _seed_22_weekday_bars_with_5d_rally_1d_dip(session, target_date):
    dates = []
    d = target_date
    while len(dates) < 22:
        if d.weekday() < 5:
            dates.append(d)
        d -= timedelta(days=1)
    dates.reverse()
    # Gentle climb from 4.80 up to 5.20 over 21 sessions, then a -0.4% pullback on target_date
    for i, dt_d in enumerate(dates[:-1]):
        px = round(4.80 + i * 0.02, 4)
        session.add(
            PriceBar(
                symbol="HG=F",
                date=datetime(dt_d.year, dt_d.month, dt_d.day, 16, 0, tzinfo=timezone.utc),
                open=px * 0.995,
                high=px * 1.01,
                low=px * 0.99,
                close=px,
                volume=1000.0,
            )
        )
    last_close = round(5.20 * 0.996, 4)
    session.add(
        PriceBar(
            symbol="HG=F",
            date=datetime(target_date.year, target_date.month, target_date.day, 16, 0, tzinfo=timezone.utc),
            open=5.20,
            high=5.22,
            low=5.15,
            close=last_close,
            volume=1500.0,
        )
    )
    session.add(
        NewsRaw(
            url_hash=f"hash-5d-{target_date.isoformat()}",
            source="google_news",
            publisher="Reuters",
            title="Short covering lifts copper toward weekly highs",
            url=f"https://example.com/5d/{target_date.isoformat()}",
            published_at=datetime(target_date.year, target_date.month, target_date.day, 12, 0, tzinfo=timezone.utc),
            fetched_at=datetime(target_date.year, target_date.month, target_date.day, 12, 5, tzinfo=timezone.utc),
        )
    )
    session.commit()


def test_explain_date_includes_5d_context_refreshes_legacy_row_and_enforces_sign_rule(monkeypatch):
    cm.reset_rate_limit_state()
    Session = _memory_session_factory()
    session = Session()
    target_date = _recent_weekday(3)
    target = target_date.isoformat()
    _seed_22_weekday_bars_with_5d_rally_1d_dip(session, target_date)

    # Seed legacy v1 cached row (source_mode="llm") that should be refreshed in-place
    session.add(
        CuprumDateNote(
            symbol="HG=F",
            target_date=target,
            locale="tr",
            note="Eski 1G bağlamlı not.",
            price_return_1d_pct=-0.4,
            headline_count=1,
            source_mode="llm",
            model_name="gemini:gemini-3.5-flash-lite",
        )
    )
    session.commit()

    captured = []

    async def fake_gemini(system_prompt, user_prompt, **kwargs):
        captured.append((system_prompt, json.loads(user_prompt)))
        return json.dumps(
            {"note": "5 günlük yükseliş içinde seans %-0,4 soluklandı; kısa pozisyon kapamaları gündemde kaldı."},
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

    refreshed = asyncio.run(
        cm.explain_cuprum_date(
            session, symbol="HG=F", target_date_str=target, locale="tr", client_ip="2.2.2.2", settings=cfg
        )
    )
    assert refreshed["source"] == "llm"
    assert refreshed["cached"] is False
    assert refreshed["price_return_1d_pct"] == -0.4
    assert refreshed["price_return_5d_pct"] is not None and refreshed["price_return_5d_pct"] > 0
    assert len(captured) == 1
    sys_prompt, payload = captured[0]
    assert "Strict sign-consistency rule" in sys_prompt
    assert "return_5d_pct" in sys_prompt
    assert payload["horizon"] == "5d_weekly"
    assert payload["return_5d_pct"] == refreshed["price_return_5d_pct"]
    assert payload["dist_sma20_pct"] is not None and payload["dist_sma20_pct"] > 0

    # Refreshed in-place without IntegrityError
    assert session.query(CuprumDateNote).count() == 1
    row = session.query(CuprumDateNote).first()
    assert row.source_mode == cm._CACHE_SOURCE_MODE
    assert row.note == refreshed["note"]
    assert row.price_return_5d_pct == refreshed["price_return_5d_pct"]

    # Subsequent call hits db_cache with zero LLM calls and returns persisted 5D return
    second = asyncio.run(
        cm.explain_cuprum_date(
            session, symbol="HG=F", target_date_str=target, locale="tr", client_ip="3.3.3.3", settings=cfg
        )
    )
    assert second["source"] == "db_cache"
    assert second["cached"] is True
    assert second["note"] == refreshed["note"]
    assert second["price_return_5d_pct"] == refreshed["price_return_5d_pct"]
    assert len(captured) == 1

    # Deterministic fallback also includes 5-day context
    ctx = cm.build_single_date_context(session, "HG=F", target)
    tr_fb = cm._build_deterministic_date_note(target, "tr", ctx)
    en_fb = cm._build_deterministic_date_note(target, "en", ctx)
    assert "5 günlük" in tr_fb and "%-0.40" in tr_fb
    assert "5-day move" in en_fb and "-0.40%" in en_fb
    session.close()


def test_cuprum_date_notes_migration_and_lazy_5d_backfill(monkeypatch):
    from sqlalchemy import inspect, text

    from app.db import _ensure_cuprum_date_notes_schema

    cm.reset_rate_limit_state()
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # 1. Verify additive migration on a legacy cuprum_date_notes table lacking price_return_5d_pct
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE cuprum_date_notes ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "symbol VARCHAR(20) NOT NULL, "
                "target_date VARCHAR(10) NOT NULL, "
                "locale VARCHAR(8) NOT NULL, "
                "note TEXT NOT NULL, "
                "price_return_1d_pct FLOAT, "
                "headline_count INTEGER, "
                "source_mode VARCHAR(32) NOT NULL, "
                "model_name VARCHAR(100), "
                "created_at DATETIME NOT NULL)"
            )
        )
        _ensure_cuprum_date_notes_schema(conn, is_sqlite=True)
        # Idempotent second call
        _ensure_cuprum_date_notes_schema(conn, is_sqlite=True)
        cols = {c["name"] for c in inspect(conn).get_columns("cuprum_date_notes")}
        assert "price_return_5d_pct" in cols

    # 2. Verify lazy backfill on db_cache hit with zero LLM calls
    Session = _memory_session_factory()
    session = Session()
    target_date = _recent_weekday(3)
    target = target_date.isoformat()
    _seed_22_weekday_bars_with_5d_rally_1d_dip(session, target_date)

    session.add(
        CuprumDateNote(
            symbol="HG=F",
            target_date=target,
            locale="tr",
            note="Mevcut v2 notu.",
            price_return_1d_pct=None,
            price_return_5d_pct=None,
            headline_count=1,
            source_mode=cm._CACHE_SOURCE_MODE,
            model_name="gemini:gemini-3.5-flash-lite",
        )
    )
    session.commit()

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM must not be called on db_cache backfill")

    monkeypatch.setattr(cm, "create_gemini_json_completion", fail_if_called)

    res = asyncio.run(
        cm.explain_cuprum_date(session, symbol="HG=F", target_date_str=target, locale="tr")
    )
    assert res["source"] == "db_cache"
    assert res["cached"] is True
    assert res["price_return_1d_pct"] == -0.4
    assert res["price_return_5d_pct"] is not None and res["price_return_5d_pct"] > 0

    persisted = session.query(CuprumDateNote).first()
    assert persisted.price_return_1d_pct == -0.4
    assert persisted.price_return_5d_pct == res["price_return_5d_pct"]
    session.close()
