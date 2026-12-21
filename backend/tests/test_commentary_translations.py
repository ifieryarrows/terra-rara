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


def test_parse_commentary_sections_splits_inline_sections_and_blocks_cuprum_json_leak():
    raw = (
        "RISKS: 1) Crowded bullish sentiment warns of pullback. "
        "2) Regime switching is 88% toward high-volatility mean reversion. "
        "3) Chile policy reversal could snuff the spark. "
        "OPPORTUNITIES: 1) Supply disruption radar is bullish at 0.68 severity. "
        "2) The 80% cone skews upside 1.27x. "
        "3) Contrarian caution keeps expectations grounded. "
        "SYNTHESIS: Five-day tilt stays slightly bullish inside a range-bound coil. "
        "BIAS ACKNOWLEDGMENT: Pre-calibration signals are non-causal. "
        "DISCLAIMER: This is NOT financial advice.\n\n"
        'CUPRUM DIALOGUE:\n{"mood": "molten_bull", "greeting": "Good morning, trader."}'
    )
    sections = commentary_module.parse_commentary_sections(raw)
    assert len(sections["risks"]) == 3
    assert len(sections["opportunities"]) == 3
    assert sections["synthesis"] == "Five-day tilt stays slightly bullish inside a range-bound coil."
    assert '"mood"' not in sections["synthesis"]
    assert sections["bias_warning"] == "Pre-calibration signals are non-causal."
    assert sections["cuprum_daily"]["mood"] == "molten_bull"


def test_sanitize_and_parse_translations_block_json_fragments_and_untranslated_headline():
    en_sections = {"synthesis": "Balanced coil.", "risks": ["Risk 1"], "opportunities": ["Opp 1"]}
    en_cuprum = {"mood": "molten_bull", "headline": "Copper hums bullish today."}

    # Rejects truncated JSON fragment masquerading as synthesis
    bad = commentary_module._sanitize_tr_translation(
        {
            "headline": "Copper hums bullish today.",
            "synthesis": '{"mood": "molten_bull", "greeting": "Günaydın"}',
            "risks": ["{'RISKS': ['bad']}"],
            "opportunities": ["Arz daralması sürüyor."],
        },
        en_sections,
        en_cuprum,
    )
    assert bad is None

    # Drops identical untranslated EN headline while preserving valid Turkish body
    mixed = commentary_module._sanitize_tr_translation(
        {
            "headline": "Copper hums bullish today.",
            "synthesis": "Bakır beş günlük pencerede dengeli seyrediyor.",
            "risks": ["Yüksek oynaklık sürüyor."],
            "opportunities": ["Arz kesintisi fiyatı destekliyor."],
        },
        en_sections,
        en_cuprum,
    )
    assert mixed is not None
    assert mixed["headline"] is None
    assert mixed["synthesis"] == "Bakır beş günlük pencerede dengeli seyrediyor."

    # Drops completely corrupted legacy DB tr entry on read
    corrupted = json.dumps(
        {
            "tr": {
                "synthesis": '{"mood": "molten_bull", "greeting": "Günaydın", "drivers_reply":',
                "risks": [],
                "opportunities": [],
                "bias_warning": None,
                "cuprum_daily": None,
            }
        }
    )
    healed = commentary_module._parse_translations_json(corrupted)
    assert "tr" not in healed


def test_clean_section_lines_strips_bare_list_digits_and_keeps_numeric_leads():
    lines = [
        "1 Elevated trailing volatility lingers.",
        "2 Crowded bullish narrative warns.",
        "5-day outlook stays constructive.",
        "20% upside tail remains possible.",
    ]
    cleaned = commentary_module._clean_section_lines(lines)
    assert cleaned == [
        "Elevated trailing volatility lingers.",
        "Crowded bullish narrative warns.",
        "5-day outlook stays constructive.",
        "20% upside tail remains possible.",
    ]


def test_translate_commentary_to_tr_uses_full_ifm_timeout_budget(monkeypatch):
    seen_timeout = {}

    async def _fake_ifm(messages, **kwargs):
        seen_timeout["value"] = kwargs.get("timeout_seconds")
        return (
            json.dumps(
                {
                    "headline": "Bakır beş günde dengeli duruyor.",
                    "synthesis": "Bakır beş günlük pencerede dengeli seyrediyor.",
                    "risks": ["Oynaklık yüksek seyrediyor."],
                    "opportunities": ["Arz kesintisi fiyatı destekliyor."],
                },
                ensure_ascii=False,
            ),
            {},
        )

    fake_settings = SimpleNamespace(
        ifm_api_key="test-ifm",
        ifm_model="IFM/K2-Horizon-375B-A23B",
        ifm_timeout_seconds=75.0,
        ifm_reasoning_effort="low",
        openrouter_api_key=None,
        resolved_commentary_model="test/model",
        openrouter_fallback_models_list=[],
    )
    monkeypatch.setattr(commentary_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(commentary_module, "get_configured_ifm_key", lambda _s: "test-ifm")
    monkeypatch.setattr("app.ifm_client.create_ifm_chat_completion", _fake_ifm)

    result = asyncio.run(
        commentary_module._translate_commentary_to_tr(
            en_sections={"synthesis": "Copper stays balanced.", "risks": ["Vol high."], "opportunities": ["Supply tight."]},
            en_cuprum_daily=None,
        )
    )
    assert result is not None
    assert seen_timeout["value"] >= 60.0
    assert seen_timeout["value"] == 75.0


