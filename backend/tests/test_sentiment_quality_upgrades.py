"""Tests for clean sentiment v2 weighting, pre-2010/non_copper filtering, catalyst balance, and summary context."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai_engine import aggregate_daily_sentiment_v2
from app.catalyst_radar import build_catalyst_radar
from app.models import Base, DailySentimentV2, NewsProcessed, NewsRaw, NewsSentimentV2


def _make_memory_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _seed_article(
    session,
    *,
    published_at: datetime,
    final_score: float,
    relevance: float,
    confidence: float,
    event_type: str,
    publisher: str = "Reuters",
    idx: int = 1,
) -> None:
    uid = uuid.uuid4()
    raw = NewsRaw(
        url=f"https://example.com/art-{idx}-{uid.hex[:8]}",
        url_hash=f"{idx:032x}{uid.hex}",
        title=f"Copper news item {idx} ({event_type})",
        publisher=publisher,
        published_at=published_at,
        fetched_at=published_at + timedelta(minutes=5),
        run_id=uid,
    )
    session.add(raw)
    session.flush()
    proc = NewsProcessed(
        raw_id=raw.id,
        canonical_title=f"copper news item {idx}",
        canonical_title_hash=f"{idx + 5000:032x}{uid.hex}",
        cleaned_text="Copper supply and demand bulletin.",
        dedup_key=f"{idx + 9000:032x}{uid.hex}",
        dedup_version="content_v2",
        language="en",
        run_id=uid,
    )
    session.add(proc)
    session.flush()
    session.add(
        NewsSentimentV2(
            news_processed_id=proc.id,
            horizon_days=5,
            label="BULLISH" if final_score > 0.1 else ("BEARISH" if final_score < -0.1 else "NEUTRAL"),
            impact_score_llm=final_score,
            confidence_llm=confidence,
            confidence_calibrated=confidence,
            relevance_score=relevance,
            event_type=event_type,
            rule_sign=1 if final_score > 0 else (-1 if final_score < 0 else 0),
            final_score=final_score,
            finbert_pos=0.7 if final_score > 0 else 0.1,
            finbert_neu=0.2,
            finbert_neg=0.1 if final_score > 0 else 0.7,
            reasoning_json="{}",
        )
    )


def test_aggregate_daily_sentiment_v2_excludes_non_copper_and_pre2010_and_weights_quality():
    session = _make_memory_session()
    try:
        # Glitch 1970 row must be dropped completely
        _seed_article(
            session,
            published_at=datetime(1970, 1, 1, 0, 0, tzinfo=timezone.utc),
            final_score=-0.95,
            relevance=0.95,
            confidence=0.95,
            event_type="supply_disruption",
            idx=1,
        )
        # Same trading day (2026-11-16 14:00 UTC): one non_copper noise, one mixed_unclear, one strong supply_disruption
        day_dt = datetime(2026, 11, 16, 14, 0, tzinfo=timezone.utc)
        _seed_article(
            session,
            published_at=day_dt,
            final_score=-0.90,
            relevance=0.40,
            confidence=0.80,
            event_type="non_copper",
            idx=2,
        )
        _seed_article(
            session,
            published_at=day_dt,
            final_score=-0.40,
            relevance=0.45,
            confidence=0.50,
            event_type="mixed_unclear",
            idx=3,
        )
        _seed_article(
            session,
            published_at=day_dt,
            final_score=0.80,
            relevance=0.95,
            confidence=0.90,
            event_type="supply_disruption",
            idx=4,
        )
        session.commit()

        count = aggregate_daily_sentiment_v2(session)
        assert count == 1
        rows = session.query(DailySentimentV2).all()
        assert len(rows) == 1
        assert rows[0].market_date.isoformat() == "2026-11-16"
        assert rows[0].news_count == 2  # non_copper + 1970 glitch excluded
        # Clean supply_disruption (+0.80 with w=0.855) should strongly outweigh mixed_unclear (-0.40 with w=0.07875)
        assert rows[0].sentiment_index > 0.65
    finally:
        session.close()


def test_catalyst_radar_net_shock_balance_and_sentiment_summary_signal_context(monkeypatch):
    from app import main as app_main

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    with Session() as session:
        now = datetime.now(timezone.utc).replace(microsecond=0)
        # Future-dated glitch (> +2h) must not trigger radar
        _seed_article(
            session,
            published_at=now + timedelta(days=5),
            final_score=-0.95,
            relevance=0.95,
            confidence=0.95,
            event_type="demand_decrease",
            publisher="Reuters",
            idx=10,
        )
        # Corroborated supply disruption across two distinct publishers
        _seed_article(
            session,
            published_at=now - timedelta(hours=3),
            final_score=0.78,
            relevance=0.90,
            confidence=0.85,
            event_type="supply_disruption",
            publisher="Reuters",
            idx=11,
        )
        _seed_article(
            session,
            published_at=now - timedelta(hours=2),
            final_score=0.72,
            relevance=0.88,
            confidence=0.80,
            event_type="supply_disruption",
            publisher="Bloomberg",
            idx=12,
        )
        session.commit()

        radar = build_catalyst_radar(session, now=now)
        assert radar["status"] == "CATALYST_ACTIVE"
        assert radar["net_shock_balance"] > 0.50

        aggregate_daily_sentiment_v2(session)

    monkeypatch.setattr(app_main, "SessionLocal", Session)
    client = TestClient(app_main.app)
    resp = client.get("/api/sentiment/summary?days=7")
    assert resp.status_code == 200
    body = resp.json()
    assert body["index"] > 0.50
    assert "signal_context" in body
    ctx = body["signal_context"]
    assert ctx["crowding_regime"] == "CROWDED_BULLISH"
    assert ctx["contrarian_caution"] is True
    assert ctx["copper_articles_window"] == 2
