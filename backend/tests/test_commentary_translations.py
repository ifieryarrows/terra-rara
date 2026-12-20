"""Tests for fail-open Turkish commentary translation & DB roundtrip."""

import asyncio
import json
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import commentary as commentary_module
from app.db import Base
from app.models import AICommentary


def _memory_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def test_save_and_get_commentary_roundtrips_translations_json():
    session = _memory_session()
    translations = {
        "tr": {
            "headline": "Bakır beş günlük pencerede dengeli seyrediyor.",
            "synthesis": "Sıkı stoklar fiyatı desteklerken dolar baskısı yukarı yönü sınırlıyor.",
            "risks": ["Dolar endeksi +%0,8 yükseldi."],
            "opportunities": ["LME stokları %-4,2 geriledi."],
            "bias_warning": "Veri gecikmesine duyarlıdır.",
            "cuprum_daily": {
                "mood": "tempered_neutral",
                "greeting": "Teller bugün dengede uğulduyor.",
                "memory_notes": {"2026-12-11": "Tarife başlıkları oynaklığı artırdı."},
            },
        }
    }

    commentary_module.save_commentary_to_db(
        session=session,
        symbol="HG=F",
        commentary="SYNTHESIS:\nSteady.\nThis is NOT financial advice.",
        current_price=5.0,
        predicted_price=5.05,
        predicted_return=0.01,
        sentiment_label="Neutral",
        ai_stance="NEUTRAL",
        generation_mode="llm",
        translations=translations,
    )

    loaded = commentary_module.get_commentary_from_db(session, "HG=F")
    assert loaded is not None
    assert loaded["translations"] == translations

    # Updating with translations=None clears stale TR payload instead of keeping yesterday's text.
    commentary_module.save_commentary_to_db(
        session=session,
        symbol="HG=F",
        commentary="SYNTHESIS:\nUpdated.\nThis is NOT financial advice.",
        current_price=5.1,
        predicted_price=5.12,
        predicted_return=0.004,
        sentiment_label="Neutral",
        ai_stance="NEUTRAL",
        generation_mode="llm",
        translations=None,
    )
    reloaded = commentary_module.get_commentary_from_db(session, "HG=F")
    assert reloaded is not None
    assert reloaded["translations"] == {}
    row = session.query(AICommentary).filter(AICommentary.symbol == "HG=F").first()
    assert row.translations_json is None


def test_sanitize_tr_translation_locks_mood_and_date_keys():
    en_sections = {
        "synthesis": "Copper holds steady.",
        "risks": ["Dollar up 1%."],
        "opportunities": ["Stocks down 3%."],
        "bias_warning": "Latency risk.",
    }
    en_cuprum = {
        "mood": "molten_bull",
        "greeting": "Forge is warm.",
        "memory_notes": {"2026-12-11": "Volatility spiked on tariffs."},
    }
    raw_payload = {
        "headline": "Bakır ocağı sıcak tutuyor.",
        "synthesis": "Bakır dengeli ve sıcak bir beş günlük görünüm sergiliyor.",
        "risks": ["Dolar %1 yükseldi."],
        "opportunities": ["Stoklar %3 geriledi."],
        "bias_warning": "Gecikme riski mevcut.",
        "cuprum_daily": {
            "mood": "patina_bear",  # Must NOT override EN mood!
            "greeting": "Ocak sıcak.",
            "memory_notes": {
                "2026-12-11": "Tarife başlıklarıyla oynaklık sert yükseldi.",
                "2099-01-01": "Should be ignored because not in EN memory_notes.",
            },
        },
    }

    cleaned = commentary_module._sanitize_tr_translation(raw_payload, en_sections, en_cuprum)
    assert cleaned is not None
    assert cleaned["cuprum_daily"]["mood"] == "molten_bull"
    assert list(cleaned["cuprum_daily"]["memory_notes"].keys()) == ["2026-12-11"]
    assert cleaned["headline"] == "Bakır ocağı sıcak tutuyor."


def test_translate_commentary_to_tr_is_fail_open_on_llm_error(monkeypatch):
    fake_settings = SimpleNamespace(
        ifm_api_key=None,
        openrouter_api_key="test-key",
        resolved_commentary_model="test/model",
        openrouter_timeout_seconds=10.0,
        openrouter_max_retries=1,
        openrouter_rpm=18,
        openrouter_fallback_models_list=[],
        openrouter_chain_deadline_seconds=20.0,
    )
    monkeypatch.setattr(commentary_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(commentary_module, "get_configured_ifm_key", lambda _s: None)
    monkeypatch.setattr(commentary_module, "get_configured_api_keys", lambda _s: ["test-key"])

    async def boom(**_kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(commentary_module, "create_chat_completion", boom)

    res = asyncio.run(
        commentary_module._translate_commentary_to_tr(
            en_sections={"synthesis": "Copper holds steady.", "risks": [], "opportunities": []},
            en_cuprum_daily=None,
        )
    )
    assert res is None


def test_generate_and_save_commentary_stores_turkish_fallback_without_llm(monkeypatch):
    fake_settings = SimpleNamespace(
        ifm_api_key=None,
        openrouter_api_key=None,
        resolved_commentary_model="test/model",
        openrouter_max_retries=1,
        openrouter_rpm=18,
        openrouter_fallback_models_list=[],
    )
    monkeypatch.setattr(commentary_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(commentary_module, "get_configured_ifm_key", lambda _s: None)
    monkeypatch.setattr(commentary_module, "get_configured_api_keys", lambda _s: [])

    session = _memory_session()
    asyncio.run(
        commentary_module.generate_and_save_commentary(
            session=session,
            symbol="HG=F",
            current_price=5.0,
            predicted_price=5.1,
            predicted_return=0.02,
            sentiment_index=0.25,
            sentiment_label="Bullish",
            top_influencers=[],
            news_count=6,
        )
    )

    loaded = commentary_module.get_commentary_from_db(session, "HG=F")
    assert loaded is not None
    tr = loaded["translations"]["tr"]
    assert "yedek şablon" in tr["synthesis"]
    assert "%2,00" in tr["synthesis"]
    assert len(tr["risks"]) == 3
    assert len(tr["opportunities"]) >= 1
    assert json.loads(session.query(AICommentary).first().translations_json)["tr"]["headline"]


def test_parse_translations_json_self_heals_turkish_dict_string():
    raw = json.dumps(
        {
            "tr": {
                "synthesis": (
                    "{'RİSKLER': ['Yüksek oynaklık sürüyor.'], "
                    "'FIRSATLAR': ['Arz şoku fiyatı destekliyor.'], "
                    "'SENTEZ': 'Bakır beş günlük pencerede dengeli.', "
                    "'YANLILIK_KABULÜ': 'Veri gecikmesine duyarlıdır.'}"
                ),
                "risks": [],
                "opportunities": [],
                "bias_warning": None,
            }
        },
        ensure_ascii=False,
    )
    parsed = commentary_module._parse_translations_json(raw)
    tr = parsed["tr"]
    assert tr["synthesis"] == "Bakır beş günlük pencerede dengeli."
    assert tr["risks"] == ["Yüksek oynaklık sürüyor."]
    assert tr["opportunities"] == ["Arz şoku fiyatı destekliyor."]
    assert tr["bias_warning"] == "Veri gecikmesine duyarlıdır."
