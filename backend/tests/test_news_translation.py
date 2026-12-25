"""Tests for batch Turkish news translation engine and /api/news localization exposure."""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main as main_module
from app import news_translation as nt
from app.db import Base
from app.gemini_client import GeminiError
from app.models import NewsProcessed, NewsRaw, NewsSentimentV2
from app.settings import Settings


def _memory_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def _seed_news(session, *, title, description=None, reasoning=None, language="en", dedup_key="k1"):
    from datetime import timedelta
    now = datetime.now(timezone.utc) - timedelta(minutes=2)
    raw = NewsRaw(
        url_hash=f"raw-{dedup_key}",
        source="google_news",
        publisher="Reuters",
        title=title,
        description=description,
        url=f"https://example.com/{dedup_key}",
        published_at=now,
        fetched_at=now,
    )
    session.add(raw)
    session.flush()
    processed = NewsProcessed(
        raw_id=raw.id,
        canonical_title=title.lower(),
        canonical_title_hash=f"hash-{dedup_key}",
        cleaned_text=f"{title} {description or ''}".strip(),
        dedup_key=f"proc-{dedup_key}",
        language=language,
    )
    session.add(processed)
    session.flush()
    if reasoning is not None:
        sent = NewsSentimentV2(
            news_processed_id=processed.id,
            horizon_days=5,
            label="BULLISH",
            impact_score_llm=0.55,
            confidence_llm=0.80,
            confidence_calibrated=0.76,
            relevance_score=0.90,
            event_type="supply_disruption",
            rule_sign=1,
            final_score=0.52,
            finbert_pos=0.7,
            finbert_neu=0.2,
            finbert_neg=0.1,
            reasoning_json=json.dumps({"reasoning": reasoning}),
        )
        session.add(sent)
    session.commit()
    return raw, processed


def test_batch_translation_uses_gemini_35_flash_lite_dedups_desc_and_skips_second_run(monkeypatch):
    Session = _memory_session_factory()
    session = Session()
    _, p1 = _seed_news(
        session,
        title="Copper jumps 3% on Chile supply disruption - Reuters",
        description="Copper jumps 3% on Chile supply disruption - Reuters",
        reasoning="Tight supply boosts 5-day price outlook.",
        dedup_key="a1",
    )
    _, p2 = _seed_news(
        session,
        title="Rio Tinto buys $228M stake in McEwen Copper",
        description="Stellantis exits Los Azules project.",
        reasoning="Signals strong institutional conviction in copper.",
        dedup_key="a2",
    )
    # Already Turkish row should be ignored.
    _, p_tr = _seed_news(
        session,
        title="Bakır fiyatları yükseldi",
        description="Yerli haber",
        language="tr",
        dedup_key="a3",
    )

    calls = []

    async def fake_gemini(system_prompt, user_prompt, **kwargs):
        calls.append((kwargs.get("model"), json.loads(user_prompt)))
        items = json.loads(user_prompt)["items"]
        payload = {
            "items": [
                {
                    "id": item["id"],
                    "title": (
                        "Bakır Şili arz kesintisiyle %3 yükseldi - Reuters"
                        if item["id"] == p1.id
                        else "Rio Tinto, McEwen Copper'da 228 milyon dolarlık hisse aldı"
                    ),
                    "description": (
                        None
                        if item["id"] == p1.id
                        else "Stellantis, Los Azules projesinden çıkıyor."
                    ),
                    "reasoning": (
                        "Sıkı arz 5 günlük fiyat görünümünü destekliyor."
                        if item["id"] == p1.id
                        else "Bakırda güçlü kurumsal güvene işaret ediyor."
                    ),
                }
                for item in items
            ]
        }
        return json.dumps(payload, ensure_ascii=False), {"usageMetadata": {"totalTokenCount": 500}}

    monkeypatch.setattr(nt, "get_configured_gemini_key", lambda settings=None: "test-gemini-key")
    monkeypatch.setattr(nt, "get_configured_api_keys", lambda settings=None: [])
    monkeypatch.setattr(nt, "create_gemini_json_completion", fake_gemini)

    cfg = Settings(
        gemini_api_key="test-gemini-key",
        gemini_news_translation_model="gemini-3.5-flash-lite",
        gemini_news_translation_fallback_models="gemini-3.1-flash-lite,gemini-3-flash-preview",
    )
    stats = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg, batch_size=20))

    assert stats["candidate_count"] == 2
    assert stats["translated_count"] == 2
    assert stats["batches_succeeded"] == 1
    assert stats["provider_used"] == "gemini:gemini-3.5-flash-lite"
    assert len(calls) == 1
    assert calls[0][0] == "gemini-3.5-flash-lite"

    # Duplicate description == title must NOT waste tokens in the request payload
    sent_by_id = {item["id"]: item for item in calls[0][1]["items"]}
    assert sent_by_id[p1.id]["description"] is None
    assert sent_by_id[p2.id]["description"] == "Stellantis exits Los Azules project."

    # Duplicate description is copied from translated title after save
    session.refresh(p1)
    session.refresh(p2)
    session.refresh(p_tr)
    tr1 = json.loads(p1.translations_json)["tr"]
    tr2 = json.loads(p2.translations_json)["tr"]
    assert tr1["title"] == "Bakır Şili arz kesintisiyle %3 yükseldi - Reuters"
    assert tr1["description"] == tr1["title"]
    assert tr2["description"] == "Stellantis, Los Azules projesinden çıkıyor."
    assert p_tr.translations_json is None

    # Second run skips already-translated rows
    stats2 = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg, batch_size=20))
    assert stats2["candidate_count"] == 0
    assert stats2["translated_count"] == 0
    assert stats2["skipped_reason"] == "no_candidates"
    assert len(calls) == 1


def test_batch_translation_falls_back_gemini_chain_and_openrouter(monkeypatch):
    Session = _memory_session_factory()
    session = Session()
    _, p1 = _seed_news(session, title="Copper mine strike halts output", reasoning="Supply shock.", dedup_key="f1")

    gemini_models = []

    async def failing_first_gemini(system_prompt, user_prompt, **kwargs):
        m = kwargs.get("model")
        gemini_models.append(m)
        if m == "gemini-3.5-flash-lite":
            raise GeminiError("503 high demand", status_code=503, category="provider_5xx", model=m)
        return json.dumps({
            "items": [{"id": p1.id, "title": "Bakır maden grevi üretimi durdurdu", "description": None, "reasoning": "Arz şoku."}]
        }), {}

    monkeypatch.setattr(nt, "get_configured_gemini_key", lambda settings=None: "test-gemini-key")
    monkeypatch.setattr(nt, "get_configured_api_keys", lambda settings=None: ["or-key"])
    monkeypatch.setattr(nt, "create_gemini_json_completion", failing_first_gemini)

    cfg = Settings(
        gemini_api_key="test-gemini-key",
        openrouter_api_key="or-key",
        gemini_news_translation_model="gemini-3.5-flash-lite",
        gemini_news_translation_fallback_models="gemini-3.1-flash-lite,gemini-3-flash-preview",
    )
    stats = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg))
    assert gemini_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert stats["provider_used"] == "gemini:gemini-3.1-flash-lite"

    # Now verify OpenRouter Gemma 4 fallback when all Gemini models fail
    _, p2 = _seed_news(session, title="LME stocks fall 4%", reasoning="Bullish draw.", dedup_key="f2")

    async def all_gemini_fail(system_prompt, user_prompt, **kwargs):
        raise GeminiError("429 quota", status_code=429, category="rate_limit", model=kwargs.get("model"))

    async def fake_openrouter(**kwargs):
        assert kwargs["model"] == "google/gemma-4-31b-it:free"
        assert kwargs["fallback_models"] == ["google/gemma-4-26b-a4b-it:free"]
        return {
            "_coppermind": {"actual_model": "google/gemma-4-31b-it:free"},
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "items": [{"id": p2.id, "title": "LME stokları %4 geriledi", "description": None, "reasoning": "Boğa yönlü stok çekilişi."}]
                    })
                }
            }],
        }

    monkeypatch.setattr(nt, "create_gemini_json_completion", all_gemini_fail)
    monkeypatch.setattr(nt, "create_chat_completion", fake_openrouter)

    stats_or = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg))
    assert stats_or["translated_count"] == 1
    assert stats_or["provider_used"] == "openrouter:google/gemma-4-31b-it:free"


def test_batch_translation_fail_open_and_rejects_structured_blobs(monkeypatch):
    Session = _memory_session_factory()
    session = Session()
    _seed_news(session, title="Copper steady", reasoning="Neutral day.", dedup_key="z1")

    async def always_fail(system_prompt, user_prompt, **kwargs):
        raise GeminiError("401 bad key", status_code=401, category="auth", model=kwargs.get("model"))

    monkeypatch.setattr(nt, "get_configured_gemini_key", lambda settings=None: "bad-key")
    monkeypatch.setattr(nt, "get_configured_api_keys", lambda settings=None: [])
    monkeypatch.setattr(nt, "create_gemini_json_completion", always_fail)

    cfg = Settings(gemini_api_key="bad-key")
    stats = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg))
    assert stats["translated_count"] == 0
    assert stats["batches_attempted"] == 1

    # Structured JSON/dict blob must be rejected by parse_news_translations
    blob_json = json.dumps({"tr": {"title": "{'RISKS': ['bad']}", "description": "Temiz", "reasoning": None}})
    assert nt.parse_news_translations(blob_json) is None

    # Clean entry survives
    good_json = json.dumps({"tr": {"title": "Bakır dengede", "description": " - Kısa özet", "reasoning": "Nötr"}})
    parsed = nt.parse_news_translations(good_json)
    assert parsed == {"tr": {"title": "Bakır dengede", "description": "Kısa özet", "reasoning": "Nötr"}}


def test_news_endpoints_expose_translations_and_search_turkish(monkeypatch):
    Session = _memory_session_factory()
    session = Session()
    _, processed = _seed_news(
        session,
        title="Rio Tinto buys stake in Los Azules",
        description="A $228M copper deal.",
        reasoning="Institutional demand rises.",
        dedup_key="api1",
    )
    processed.translations_json = json.dumps(
        {
            "tr": {
                "title": "Rio Tinto, Los Azules hissesini satın aldı",
                "description": "228 milyon dolarlık bakır anlaşması.",
                "reasoning": "Kurumsal talep artıyor.",
            }
        },
        ensure_ascii=False,
    )
    processed_id = int(processed.id)
    session.commit()
    session.close()

    main_module._news_list_cache.clear()
    main_module._news_stats_cache.clear()
    monkeypatch.setattr(main_module, "SessionLocal", Session)

    client = TestClient(main_module.app)
    res = client.get("/api/news?limit=10&since_hours=168&search=hissesini")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 1
    assert body["items"][0]["translations"]["tr"]["title"] == "Rio Tinto, Los Azules hissesini satın aldı"

    detail = client.get(f"/api/news/{processed_id}")
    assert detail.status_code == 200
    assert detail.json()["translations"]["tr"]["reasoning"] == "Kurumsal talep artıyor."


def test_untranslated_reasoning_triggers_fallback_and_self_heals_existing_rows(monkeypatch):
    Session = _memory_session_factory()
    session = Session()
    _, p_new = _seed_news(
        session,
        title="Anglo American extends Los Bronces copper mine suspension",
        description="Anglo American extends Los Bronces copper mine suspension",
        reasoning="Los Bronces mine suspension extended removes significant supply from market",
        dedup_key="u1",
    )
    # Seed a previously broken row (title TR, reasoning verbatim EN — Dec 25 gemini-3.1-flash-lite bug)
    _, p_broken = _seed_news(
        session,
        title="Chile copper mine halted for 15 more days",
        description="Chile copper mine halted for 15 more days",
        reasoning="Chile mine halt extends supply tightening for copper",
        dedup_key="u2",
    )
    p_broken.translations_json = json.dumps(
        {
            "tr": {
                "title": "Şili'deki bakır madeni 15 gün daha durduruldu",
                "description": "Şili'deki bakır madeni 15 gün daha durduruldu",
                "reasoning": "Chile mine halt extends supply tightening for copper",
            }
        },
        ensure_ascii=False,
    )
    session.commit()

    models_called = []

    async def mock_gemini(system_prompt, user_prompt, **kwargs):
        m = kwargs.get("model")
        models_called.append(m)
        items = json.loads(user_prompt)["items"]
        if m == "gemini-3.5-flash-lite":
            raise GeminiError("503 high demand", status_code=503, category="provider_5xx", model=m)
        if m == "gemini-3.1-flash-lite":
            # Reproduces bug: translates title but copies reasoning verbatim in English
            return json.dumps(
                {
                    "items": [
                        {
                            "id": item["id"],
                            "title": "TR Başlık " + str(item["id"]),
                            "description": None,
                            "reasoning": item["reasoning"],
                        }
                        for item in items
                    ]
                },
                ensure_ascii=False,
            ), {}
        # gemini-3-flash-preview translates all fields properly
        return json.dumps(
            {
                "items": [
                    {
                        "id": item["id"],
                        "title": (
                            "Anglo American, Los Bronces bakır madeni duruşunu uzattı"
                            if item["id"] == p_new.id
                            else "Şili'deki bakır madeni 15 gün daha durduruldu"
                        ),
                        "description": None,
                        "reasoning": (
                            "Los Bronces madenindeki duruşun uzaması piyasadan önemli arz çekiyor"
                            if item["id"] == p_new.id
                            else "Şili'deki maden duruşu bakırda arz sıkışıklığını uzatıyor"
                        ),
                    }
                    for item in items
                ]
            },
            ensure_ascii=False,
        ), {}

    monkeypatch.setattr(nt, "get_configured_gemini_key", lambda settings=None: "test-gemini-key")
    monkeypatch.setattr(nt, "get_configured_api_keys", lambda settings=None: [])
    monkeypatch.setattr(nt, "create_gemini_json_completion", mock_gemini)

    cfg = Settings(
        gemini_api_key="test-gemini-key",
        gemini_news_translation_model="gemini-3.5-flash-lite",
        gemini_news_translation_fallback_models="gemini-3.1-flash-lite,gemini-3-flash-preview",
    )
    stats = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg, batch_size=20))

    assert stats["candidate_count"] == 2
    assert stats["translated_count"] == 2
    assert stats["provider_used"] == "gemini:gemini-3-flash-preview"
    assert models_called == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"]

    session.refresh(p_new)
    session.refresh(p_broken)
    tr_new = json.loads(p_new.translations_json)["tr"]
    tr_broken = json.loads(p_broken.translations_json)["tr"]
    assert "önemli arz çekiyor" in tr_new["reasoning"]
    assert "arz sıkışıklığını uzatıyor" in tr_broken["reasoning"]

    # Next run should see 0 candidates (already healed)
    stats2 = asyncio.run(nt.translate_untranslated_recent_news(session, settings=cfg, batch_size=20))
    assert stats2["candidate_count"] == 0
    assert stats2["skipped_reason"] == "no_candidates"
