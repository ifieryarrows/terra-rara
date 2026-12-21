"""Offline tests for the multi-source Exogenous Catalyst & Narrative Shock Radar (0-72h)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.catalyst_radar import build_catalyst_radar
from app.commentary import _build_catalyst_prompt_block
from app.models import NewsProcessed, NewsRaw, NewsSentimentV2


def _make_memory_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    NewsRaw.__table__.create(bind=engine)
    NewsProcessed.__table__.create(bind=engine)
    NewsSentimentV2.__table__.create(bind=engine)
    return engine, sessionmaker(bind=engine)


def _insert_scored_article(
    session,
    *,
    idx: int,
    published_at: datetime,
    publisher: str,
    event_type: str,
    impact: float,
    final_score: float | None = None,
    relevance: float = 0.90,
    confidence: float = 0.85,
    horizon_days: int = 5,
):
    raw = NewsRaw(
        url=f"https://example.com/{idx}",
        url_hash=f"uh-{idx:060d}",
        title=f"Copper event {idx}: {event_type}",
        source="newsapi",
        publisher=publisher,
        published_at=published_at,
    )
    session.add(raw)
    session.flush()
    proc = NewsProcessed(
        raw_id=raw.id,
        canonical_title=raw.title,
        canonical_title_hash=f"th-{idx:060d}",
        dedup_key=f"dk-{idx:060d}",
        language="en",
    )
    session.add(proc)
    session.flush()
    eff_final = impact * 0.9 if final_score is None else final_score
    sent = NewsSentimentV2(
        news_processed_id=proc.id,
        horizon_days=horizon_days,
        label="BULLISH" if impact > 0 else ("BEARISH" if impact < 0 else "NEUTRAL"),
        impact_score_llm=impact,
        confidence_llm=confidence,
        confidence_calibrated=confidence,
        relevance_score=relevance,
        event_type=event_type,
        rule_sign=1 if impact > 0 else (-1 if impact < 0 else 0),
        final_score=eff_final,
        finbert_pos=0.7 if impact > 0 else 0.1,
        finbert_neu=0.2,
        finbert_neg=0.1 if impact > 0 else 0.7,
    )
    session.add(sent)
    session.flush()


def _seed_weekday_baseline(
    session,
    *,
    now: datetime,
    window_hours: int = 72,
    start_idx: int = 100,
    weekdays: int = 12,
    publishers_per_day: int = 2,
    supply_every_day: bool = False,
    base_impact: float = 0.25,
    alternate_final_delta: float = 0.02,
) -> int:
    """Seed ``weekdays`` distinct weekday dates strictly before ``window_start.date()``."""
    idx = start_idx
    cursor = (now - timedelta(hours=window_hours)) - timedelta(days=1)
    seeded_days = 0
    while seeded_days < weekdays:
        if cursor.weekday() < 5:
            day_dt = cursor.replace(hour=14, minute=0, second=0, microsecond=0)
            for p in range(publishers_per_day):
                ev = "demand_increase"
                if supply_every_day and p == 0 and (seeded_days % 4 == 0):
                    ev = "supply_disruption"
                fin = base_impact + (alternate_final_delta if p % 2 == 0 else -alternate_final_delta)
                _insert_scored_article(
                    session,
                    idx=idx,
                    published_at=day_dt - timedelta(minutes=p * 10),
                    publisher=f"BasePub{p}",
                    event_type=ev,
                    impact=base_impact,
                    final_score=fin,
                    relevance=0.80,
                )
                idx += 1
            seeded_days += 1
        cursor -= timedelta(days=1)
    return idx


def test_quiet_when_only_low_relevance_or_non_copper():
    engine, Session = _make_memory_db()
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            _insert_scored_article(
                session,
                idx=1,
                published_at=now - timedelta(hours=4),
                publisher="Reuters",
                event_type="non_copper",
                impact=0.90,
                relevance=0.95,
            )
            _insert_scored_article(
                session,
                idx=2,
                published_at=now - timedelta(hours=3),
                publisher="Bloomberg",
                event_type="supply_disruption",
                impact=0.80,
                relevance=0.40,
            )
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["status"] == "QUIET"
            assert radar["cone_override_warning"] is False
            assert radar["dominant_cluster"] is None
    finally:
        engine.dispose()


def test_single_source_triggers_watch_not_catalyst_active():
    """Anti-false-alarm guard: one publisher alone cannot trigger CATALYST_ACTIVE."""
    engine, Session = _make_memory_db()
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            for idx in (1, 2):
                _insert_scored_article(
                    session,
                    idx=idx,
                    published_at=now - timedelta(hours=idx * 2),
                    publisher="SingleBlog",
                    event_type="supply_disruption",
                    impact=0.85,
                    relevance=0.92,
                )
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["status"] == "WATCH"
            assert radar["cone_override_warning"] is False
            assert radar["dominant_cluster"] is not None
            assert radar["dominant_cluster"]["distinct_sources"] == 1
            assert radar["dominant_cluster"]["corroborated"] is False
    finally:
        engine.dispose()


def test_multi_source_corroboration_triggers_catalyst_active_and_endpoint():
    engine, Session = _make_memory_db()
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            _insert_scored_article(
                session,
                idx=1,
                published_at=now - timedelta(hours=3),
                publisher="Reuters",
                event_type="policy_drag",
                impact=-0.82,
                relevance=0.94,
            )
            _insert_scored_article(
                session,
                idx=2,
                published_at=now - timedelta(hours=5),
                publisher="Bloomberg",
                event_type="policy_drag",
                impact=-0.76,
                relevance=0.91,
            )
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["status"] == "CATALYST_ACTIVE"
            assert radar["cone_override_warning"] is True
            assert "corroborated across 2 sources" in (radar["cone_warning_message"] or "")
            dom = radar["dominant_cluster"]
            assert dom["event_type"] == "policy_drag"
            assert dom["direction"] == "BEARISH"
            assert dom["article_count_24h"] == 2
            assert dom["distinct_sources"] == 2
            assert len(dom["top_headlines"]) == 2
    finally:
        engine.dispose()


def test_catalysts_api_endpoint_reads_session(monkeypatch):
    from app import main as main_module

    engine, Session = _make_memory_db()
    now = datetime.now(timezone.utc)
    try:
        with Session() as session:
            _insert_scored_article(
                session,
                idx=10,
                published_at=now - timedelta(hours=2),
                publisher="Mining.com",
                event_type="inventory_draw",
                impact=0.72,
                relevance=0.88,
            )
            session.commit()

        monkeypatch.setattr(main_module, "SessionLocal", Session)
        client = TestClient(main_module.app)
        resp = client.get("/api/news/catalysts?window_hours=72")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "WATCH"
        assert body["dominant_cluster"]["event_type"] == "inventory_draw"
    finally:
        engine.dispose()


def test_zero_leakage_future_articles_ignored():
    """Inserting extreme articles after ``now`` must yield bit-identical Radar v2 output."""
    engine, Session = _make_memory_db()
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            idx = _seed_weekday_baseline(session, now=now, weekdays=12, publishers_per_day=2)
            for p in range(4):
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=2 + p),
                    publisher=f"ActivePub{p}",
                    event_type="demand_increase",
                    impact=0.35,
                    final_score=0.35 if p % 2 == 0 else -0.35,
                    relevance=0.85,
                )
            session.commit()

            radar_before = build_catalyst_radar(session, now=now, horizon_days=5)

            for offset_h in (1, 24):
                _insert_scored_article(
                    session,
                    idx=idx + 50 + offset_h,
                    published_at=now + timedelta(hours=offset_h),
                    publisher=f"FutureWire{offset_h}",
                    event_type="supply_disruption",
                    impact=0.99,
                    final_score=0.99,
                    relevance=0.99,
                )
            session.commit()

            radar_after = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar_before == radar_after
    finally:
        engine.dispose()


def test_narrative_shift_elevates_quiet_clusters():
    """Publisher burst + wide sentiment disagreement elevates WATCH/HIGH with zero clusters."""
    engine, Session = _make_memory_db()
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            idx = _seed_weekday_baseline(
                session,
                now=now,
                weekdays=12,
                publishers_per_day=2,
                base_impact=0.22,
                alternate_final_delta=0.02,
            )
            # 7 distinct publishers on the active weekday with polarized scores (< 0.55 so zero clusters).
            for p in range(7):
                fin = 0.50 if p % 2 == 0 else -0.50
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=1 + p),
                    publisher=f"Wire{p}",
                    event_type="demand_increase",
                    impact=0.35,
                    final_score=fin,
                    relevance=0.85,
                )
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["dominant_cluster"] is None
            assert radar["status"] == "WATCH"
            assert radar["cone_override_warning"] is True
            assert radar["headline_regime"] == "NARRATIVE_SHIFT"
            assert radar["volatility_risk_tier"] == "HIGH"
            assert radar["publisher_burst_z"] is not None and radar["publisher_burst_z"] > 1.5
            assert (
                radar["sentiment_dispersion_z"] is not None
                and radar["sentiment_dispersion_z"] > 1.5
            )
            assert radar["narrative_shock_score"] is not None and radar["narrative_shock_score"] >= 0.65
    finally:
        engine.dispose()


def test_volume_invariant_crowded_bull_exhaustion():
    """Flags CROWDED_BULL_EXHAUSTION on both HI surges and moderate-impact supply crowding."""
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)

    # (a) High-impact supply surge (hi_sup >= 2 and supply_share_z >= 0.75).
    engine1, Session1 = _make_memory_db()
    try:
        with Session1() as session:
            idx = _seed_weekday_baseline(
                session,
                now=now,
                weekdays=12,
                publishers_per_day=4,
                supply_every_day=True,
            )
            for p in range(3):
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=2 + p * 3),
                    publisher=f"SupWire{p}",
                    event_type="supply_disruption",
                    impact=0.70,
                    relevance=0.90,
                )
            _insert_scored_article(
                session,
                idx=idx + 3,
                published_at=now - timedelta(hours=4),
                publisher="DemWire0",
                event_type="demand_increase",
                impact=0.30,
                relevance=0.85,
            )
            session.commit()
            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["exhaustion_warning"] is True
            assert radar["headline_regime"] == "CROWDED_BULL_EXHAUSTION"
            assert radar["supply_share_z"] is not None and radar["supply_share_z"] >= 0.75
            assert radar["exhaustion_message"] is not None
    finally:
        engine1.dispose()

    # (b) Moderate-impact crowd surge with zero clusters (act_supply >= 3 and supply_share_z >= 1.50).
    engine2, Session2 = _make_memory_db()
    try:
        with Session2() as session:
            idx = _seed_weekday_baseline(
                session,
                now=now,
                weekdays=12,
                publishers_per_day=4,
                supply_every_day=True,
            )
            for p in range(4):
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=2 + p * 2),
                    publisher=f"ModSup{p}",
                    event_type="supply_disruption",
                    impact=0.30,
                    final_score=0.32,
                    relevance=0.60,
                )
            session.commit()
            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["dominant_cluster"] is None
            assert radar["status"] == "WATCH"
            assert radar["cone_override_warning"] is True
            assert radar["exhaustion_warning"] is True
            assert radar["headline_regime"] == "CROWDED_BULL_EXHAUSTION"
            assert radar["supply_share_z"] is not None and radar["supply_share_z"] >= 1.50
    finally:
        engine2.dispose()

    # (c) Negative control: normal baseline share does NOT trigger exhaustion.
    engine3, Session3 = _make_memory_db()
    try:
        with Session3() as session:
            idx = _seed_weekday_baseline(
                session,
                now=now,
                weekdays=12,
                publishers_per_day=4,
                supply_every_day=True,
            )
            for p in range(4):
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=2 + p * 2),
                    publisher=f"NormWire{p}",
                    event_type="demand_increase",
                    impact=0.60 if p == 0 else 0.30,
                    relevance=0.85,
                )
            session.commit()
            normal_radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert normal_radar["exhaustion_warning"] is False
            assert normal_radar["headline_regime"] != "CROWDED_BULL_EXHAUSTION"
    finally:
        engine3.dispose()

    # (d) Real corroborated supply shock with mild share z and quiet publisher volume stays CORROBORATED_CATALYST.
    engine4, Session4 = _make_memory_db()
    try:
        with Session4() as session:
            idx = _seed_weekday_baseline(
                session,
                now=now,
                weekdays=12,
                publishers_per_day=4,
                supply_every_day=True,
            )
            # 2 supply + 12 calm demand across 24h -> corroborated supply cluster with mild share z (< 1.25)
            for p in range(2):
                _insert_scored_article(
                    session,
                    idx=idx + p,
                    published_at=now - timedelta(hours=3 + p * 2),
                    publisher=f"MineWire{p}",
                    event_type="supply_disruption",
                    impact=0.70,
                    relevance=0.90,
                )
            for p in range(12):
                _insert_scored_article(
                    session,
                    idx=idx + 10 + p,
                    published_at=now - timedelta(hours=4 + p * 3),
                    publisher=f"MacroWire{p % 4}",
                    event_type="demand_increase",
                    impact=0.25,
                    relevance=0.65,
                )
            session.commit()
            corr_radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert corr_radar["status"] == "CATALYST_ACTIVE"
            assert corr_radar["supply_share_z"] is None or corr_radar["supply_share_z"] < 1.25
            assert corr_radar["exhaustion_warning"] is False
            assert corr_radar["headline_regime"] == "CORROBORATED_CATALYST"
    finally:
        engine4.dispose()


def test_weekend_articles_excluded_from_weekday_baseline_dilution():
    """Saturday/Sunday baseline rows must not dilute weekday publisher_burst_z."""
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    engine_clean, SessionClean = _make_memory_db()
    engine_wknd, SessionWknd = _make_memory_db()
    try:
        for eng_sess, add_weekend in ((SessionClean, False), (SessionWknd, True)):
            with eng_sess() as session:
                idx = _seed_weekday_baseline(session, now=now, weekdays=10, publishers_per_day=3)
                if add_weekend:
                    # Insert sparse Sat/Sun baseline rows strictly before window_start.
                    for wknd_day in (
                        datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc),
                        datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc),
                        datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc),
                        datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc),
                    ):
                        _insert_scored_article(
                            session,
                            idx=idx,
                            published_at=wknd_day,
                            publisher="WeekendOnlyPub",
                            event_type="demand_increase",
                            impact=0.20,
                            relevance=0.80,
                        )
                        idx += 1
                for p in range(5):
                    _insert_scored_article(
                        session,
                        idx=idx + p,
                        published_at=now - timedelta(hours=1 + p),
                        publisher=f"ActPub{p}",
                        event_type="demand_increase",
                        impact=0.30,
                        relevance=0.85,
                    )
                session.commit()
                if add_weekend:
                    radar_wknd = build_catalyst_radar(session, now=now, horizon_days=5)
                else:
                    radar_clean = build_catalyst_radar(session, now=now, horizon_days=5)
        assert radar_wknd["publisher_burst_z"] == radar_clean["publisher_burst_z"]
    finally:
        engine_clean.dispose()
        engine_wknd.dispose()


def test_commentary_prompt_block_emits_exhaustion_and_shock_fields():
    block = _build_catalyst_prompt_block(
        {
            "status": "CATALYST_ACTIVE",
            "net_shock_balance": 0.62,
            "volatility_risk_tier": "HIGH",
            "narrative_shock_score": 0.81,
            "headline_regime": "CROWDED_BULL_EXHAUSTION",
            "exhaustion_warning": True,
            "exhaustion_message": "Supply headlines are crowded — watch sell-the-news pullback risk.",
            "dominant_cluster": {
                "label": "Supply Disruption",
                "direction": "BULLISH",
                "distinct_sources": 4,
                "severity_score": 0.84,
                "top_headlines": [{"title": "Escondida output falls sharply"}],
            },
        },
        None,
    )
    assert "vol risk HIGH" in block
    assert "narrative shock score 0.81" in block
    assert "CROWDED_BULL_EXHAUSTION" in block
    assert "do NOT treat as naive linear bullish continuation" in block
    assert "sell-the-news pullback risk" in block
