"""Batch Turkish translation engine for recent copper news articles.

Runs inside the background worker (Stage 2.5) after sentiment scoring so
``/api/news`` stays strictly snapshot-only with zero inline LLM calls.
Uses ``gemini-3.5-flash-lite`` as primary (preserving ``gemini-3-flash-preview``
quota for daily Desk Synthesis / Cuprum commentary), with ``gemini-3.1-flash-lite``
-> ``gemini-3-flash-preview`` -> OpenRouter free multilingual models as fail-open
fallbacks.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import or_

from .commentary import (
    _clean_json_content,
    _extract_chat_message_content,
    _looks_like_structured_blob,
    _repair_json_string,
)
from .gemini_client import (
    GeminiError,
    create_gemini_json_completion,
    get_configured_gemini_key,
)
from .models import NewsProcessed, NewsRaw, NewsSentimentV2
from .openrouter_client import create_chat_completion, get_configured_api_keys
from .settings import Settings, get_settings

logger = logging.getLogger(__name__)

_NEWS_TR_SYSTEM_PROMPT = """\
You are a senior Turkish financial-wire translator specializing in base metals and COMEX/LME copper markets.
Translate the JSON payload {"items": [{"id": int, "title": str, "description": str|null, "reasoning": str|null}]}
into natural, concise, publication-grade Turkish news wire copy.

Return ONLY valid JSON with the EXACT same schema:
{"items": [{"id": int, "title": str, "description": str|null, "reasoning": str|null}]}

Strict rules:
1. Keep every item's integer "id" exact and include every input item once.
2. Translate EVERY non-null text field — "title", "description", AND "reasoning" — into natural Turkish.
   NEVER leave "reasoning" in English or copy the input "reasoning" verbatim; it is a user-facing
   Turkish market-impact summary that must be translated just like "title" and "description".
3. Keep null fields as null. Never invent missing descriptions or reasoning.
4. Preserve all numbers, percentages, currencies ($228M, US$228M, %5), dates, ticker symbols
   (HG=F, FCX, SCCO, BHP, RIO, TECK, COPX, DXY, CNH, LME, COMEX, SHFE), publisher names,
   and company/mine proper names (Rio Tinto, Freeport-McMoRan, Codelco, Escondida, Los Azules,
   McEwen Copper, Stellantis, BHP).
5. Domain glossary:
   - copper -> bakır (NEVER "Copper'un" or untranslated "Copper")
   - supply disruption -> arz kesintisi (NEVER "arıza")
   - supply deficit / surplus -> arz açığı / arz fazlası
   - inventory draw / build -> stok çekilişi / stok artışı
   - smelter -> izabe tesisi
   - concentrate -> konsantre
   - ore grade -> cevher tenörü
   - bullion / futures -> vadeli işlemler
   - bullish / bearish / neutral -> boğa yönlü / ayı yönlü / nötr
6. If a headline ends with a publisher attribution like " - Reuters" or " - Mining.com", keep it unchanged.
7. Output plain Turkish strings only — never embed JSON, markdown fences, or commentary outside the JSON object.
"""

_TITLE_MAX_LEN = 600
_DESC_MAX_LEN = 600
_REASONING_MAX_LEN = 500
_REASONING_KEYS = ("reasoning", "rationale", "summary", "explanation")

_TR_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s+")
_NORM_TEXT_RE = re.compile(r"[\s.,;:!?\"'()\[\]—–-]+")


def _is_untranslated_copy(source_text: Optional[str], translated_text: Optional[str]) -> bool:
    """Return True if a non-trivial English source field was copied verbatim or dropped."""
    src = (source_text or "").strip()
    if len(src) < 12 or len(src.split()) < 2:
        return False
    dst = (translated_text or "").strip()
    if not dst:
        return True
    norm_src = _NORM_TEXT_RE.sub(" ", src.lower()).strip()
    norm_dst = _NORM_TEXT_RE.sub(" ", dst.lower()).strip()
    return bool(norm_src and norm_src == norm_dst)


def _count_untranslated_reasonings(
    parsed: dict[int, dict[str, Optional[str]]],
    source_by_id: dict[int, dict[str, Any]],
) -> tuple[int, int]:
    """Return ``(untranslated_count, total_with_reasoning)`` across parsed batch items."""
    total = 0
    untranslated = 0
    for item_id, entry in parsed.items():
        src_reasoning = (source_by_id.get(item_id) or {}).get("reasoning")
        src_str = str(src_reasoning or "").strip()
        if len(src_str) < 12 or len(src_str.split()) < 2:
            continue
        total += 1
        if _is_untranslated_copy(src_str, entry.get("reasoning")):
            untranslated += 1
    return untranslated, total


def _strip_verbatim_english_reasoning(
    parsed: dict[int, dict[str, Optional[str]]],
    source_by_id: dict[int, dict[str, Any]],
) -> dict[int, dict[str, Optional[str]]]:
    """Null out any reasoning field that is an untranslated verbatim copy of the English source."""
    cleaned: dict[int, dict[str, Optional[str]]] = {}
    for item_id, entry in parsed.items():
        src_reasoning = (source_by_id.get(item_id) or {}).get("reasoning")
        if src_reasoning and _is_untranslated_copy(str(src_reasoning), entry.get("reasoning")):
            cleaned[item_id] = {**entry, "reasoning": None}
        else:
            cleaned[item_id] = entry
    return cleaned


def _extract_reasoning_text(reasoning_json: Optional[str]) -> Optional[str]:
    """Extract the human-readable rationale string from NewsSentimentV2.reasoning_json."""
    if not reasoning_json:
        return None
    try:
        blob = json.loads(reasoning_json)
    except (ValueError, TypeError):
        raw = str(reasoning_json).strip()
        return raw[:_REASONING_MAX_LEN] if raw and not _looks_like_structured_blob(raw) else None
    if isinstance(blob, dict):
        for key in _REASONING_KEYS:
            val = blob.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:_REASONING_MAX_LEN]
        return None
    if isinstance(blob, str) and blob.strip():
        return blob.strip()[:_REASONING_MAX_LEN]
    return None


def _clean_translated_field(value: Any, *, max_len: int) -> Optional[str]:
    """Normalize a single translated string field and reject structured JSON/dict leaks."""
    if not isinstance(value, str):
        return None
    text = _TR_BULLET_PREFIX_RE.sub("", value.strip()).strip()
    if not text or _looks_like_structured_blob(text):
        return None
    return text[:max_len]


def parse_news_translations(raw_json: Optional[str]) -> Optional[dict[str, dict[str, Optional[str]]]]:
    """Safely parse and validate ``NewsProcessed.translations_json`` for API responses."""
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None

    cleaned_locales: dict[str, dict[str, Optional[str]]] = {}
    for locale, payload in parsed.items():
        if not isinstance(locale, str) or not isinstance(payload, dict):
            continue
        title = _clean_translated_field(payload.get("title"), max_len=_TITLE_MAX_LEN)
        if not title:
            continue
        description = _clean_translated_field(payload.get("description"), max_len=_DESC_MAX_LEN)
        reasoning = _clean_translated_field(payload.get("reasoning"), max_len=_REASONING_MAX_LEN)
        cleaned_locales[locale.strip().lower()] = {
            "title": title,
            "description": description,
            "reasoning": reasoning,
        }
    return cleaned_locales or None


def _parse_batch_response(
    raw_text: str,
    expected_ids: set[int],
) -> dict[int, dict[str, Optional[str]]]:
    """Parse JSON batch response into ``{article_id: {title, description, reasoning}}``."""
    cleaned = _clean_json_content(raw_text)
    if not cleaned:
        return {}
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        try:
            parsed = json.loads(_repair_json_string(cleaned))
        except Exception:
            return {}

    if not isinstance(parsed, dict):
        return {}
    items = parsed.get("items")
    if not isinstance(items, list):
        return {}

    results: dict[int, dict[str, Optional[str]]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if item_id not in expected_ids:
            continue
        title = _clean_translated_field(entry.get("title"), max_len=_TITLE_MAX_LEN)
        if not title:
            continue
        results[item_id] = {
            "title": title,
            "description": _clean_translated_field(entry.get("description"), max_len=_DESC_MAX_LEN),
            "reasoning": _clean_translated_field(entry.get("reasoning"), max_len=_REASONING_MAX_LEN),
        }
    return results


async def _translate_batch_to_tr(
    batch_payload: list[dict[str, Any]],
    settings: Settings,
) -> tuple[dict[int, dict[str, Optional[str]]], Optional[str]]:
    """Translate one batch of news items to Turkish via Gemini primary -> OpenRouter free fallback."""
    if not batch_payload:
        return {}, None

    expected_ids = {int(item["id"]) for item in batch_payload}
    source_by_id = {int(item["id"]): item for item in batch_payload}
    user_prompt = json.dumps({"items": batch_payload}, ensure_ascii=False)
    best_degraded: Optional[tuple[int, dict[int, dict[str, Optional[str]]], str]] = None

    def _evaluate_candidate(
        parsed: dict[int, dict[str, Optional[str]]],
        provider_label: str,
    ) -> Optional[tuple[dict[int, dict[str, Optional[str]]], str]]:
        nonlocal best_degraded
        untranslated_n, total_r = _count_untranslated_reasonings(parsed, source_by_id)
        sanitized = _strip_verbatim_english_reasoning(parsed, source_by_id)
        if total_r > 0 and untranslated_n >= max(1, (total_r + 1) // 2):
            logger.warning(
                "News TR batch translation via %s left reasoning untranslated (%d/%d); trying next fallback",
                provider_label,
                untranslated_n,
                total_r,
            )
            if best_degraded is None or untranslated_n < best_degraded[0]:
                best_degraded = (untranslated_n, sanitized, provider_label)
            return None
        return sanitized, provider_label

    # Step A (Primary): Gemini fast/batch chain (3.5-flash-lite -> 3.1-flash-lite -> 3-flash-preview).
    gemini_key = get_configured_gemini_key(settings)
    if gemini_key:
        gemini_models = list(
            getattr(settings, "gemini_news_translation_models_list", None)
            or ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"]
        )
        gemini_timeout = float(getattr(settings, "gemini_timeout_seconds", 35.0) or 35.0)
        for cand_model in gemini_models:
            try:
                content, _ = await create_gemini_json_completion(
                    _NEWS_TR_SYSTEM_PROMPT,
                    user_prompt,
                    model=cand_model,
                    temperature=0.15,
                    max_output_tokens=8192,
                    timeout_seconds=gemini_timeout,
                    settings=settings,
                )
                parsed = _parse_batch_response(content, expected_ids)
                if parsed:
                    accepted = _evaluate_candidate(parsed, f"gemini:{cand_model}")
                    if accepted is not None:
                        return accepted
                else:
                    logger.warning("News TR batch translation via Gemini (%s) returned 0 valid items", cand_model)
            except GeminiError as exc:
                logger.warning(
                    "News TR batch translation via Gemini (%s) failed [%s] (fail-open): %s",
                    cand_model,
                    exc.category,
                    exc,
                )
                if exc.category == "auth":
                    break
            except Exception as exc:
                logger.warning(
                    "News TR batch translation via Gemini (%s) failed (fail-open): %s",
                    cand_model,
                    exc,
                )

    # Step B (Secondary): OpenRouter free multilingual chain (up to 2 models: primary + 1 fallback).
    openrouter_keys = get_configured_api_keys(settings)
    if openrouter_keys:
        raw_candidates: list[str] = []
        primary_or = getattr(settings, "resolved_translation_model", None) or "google/gemma-4-31b-it:free"
        if primary_or:
            raw_candidates.append(str(primary_or).strip())
        for cand in getattr(settings, "openrouter_translation_fallback_models_list", []) or []:
            c = str(cand).strip()
            if c and c not in raw_candidates:
                raw_candidates.append(c)

        if raw_candidates:
            primary_model = raw_candidates[0]
            fallback_models = raw_candidates[1:2]
            try:
                data = await create_chat_completion(
                    api_keys=openrouter_keys,
                    model=primary_model,
                    messages=[
                        {"role": "system", "content": _NEWS_TR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=4096,
                    temperature=0.15,
                    timeout_seconds=35.0,
                    max_retries=min(getattr(settings, "openrouter_max_retries", 1), 1),
                    rpm=getattr(settings, "openrouter_rpm", 12),
                    fallback_models=fallback_models,
                    chain_deadline_seconds=min(getattr(settings, "openrouter_chain_deadline_seconds", 120.0), 75.0),
                    response_format={"type": "json_object"},
                    extra_payload={"reasoning": {"enabled": False, "exclude": True}},
                    referer="https://copper-mind.vercel.app",
                    title="CopperMind News TR Batch Translation",
                )
                content = _extract_chat_message_content(data)
                if content:
                    parsed = _parse_batch_response(content, expected_ids)
                    if parsed:
                        used_model = (
                            (data.get("_coppermind") or {}).get("actual_model")
                            or data.get("model")
                            or primary_model
                        )
                        accepted = _evaluate_candidate(parsed, f"openrouter:{used_model}")
                        if accepted is not None:
                            return accepted
            except Exception as exc:
                logger.warning("News TR batch translation via OpenRouter failed (fail-open): %s", exc)

    if best_degraded is not None:
        return best_degraded[1], best_degraded[2]

    return {}, None


def _merge_locale_json(existing_raw: Optional[str], locale: str, entry: dict[str, Optional[str]]) -> str:
    """Merge a translated locale payload into an existing JSON blob string."""
    base: dict[str, Any] = {}
    if existing_raw:
        try:
            loaded = json.loads(existing_raw)
            if isinstance(loaded, dict):
                base = loaded
        except (TypeError, ValueError):
            base = {}
    base[locale] = entry
    return json.dumps(base, ensure_ascii=False)


async def translate_untranslated_recent_news(
    session,
    *,
    settings: Optional[Settings] = None,
    max_articles: Optional[int] = None,
    batch_size: Optional[int] = None,
    lookback_days: Optional[int] = None,
) -> dict[str, Any]:
    """Batch-translate recent untranslated news rows into Turkish and persist on ``NewsProcessed``.

    Fail-open: persists each completed batch immediately, stops remaining batches if a batch
    exhausts all providers, and never raises on upstream LLM failure.
    """
    active_settings = settings or get_settings()
    stats: dict[str, Any] = {
        "translated_count": 0,
        "candidate_count": 0,
        "batches_attempted": 0,
        "batches_succeeded": 0,
        "provider_used": None,
        "skipped_reason": None,
    }

    if not bool(getattr(active_settings, "news_translation_enabled", True)):
        stats["skipped_reason"] = "disabled"
        return stats

    if not get_configured_gemini_key(active_settings) and not get_configured_api_keys(active_settings):
        stats["skipped_reason"] = "no_provider_configured"
        return stats

    resolved_max = max(1, int(max_articles if max_articles is not None else getattr(active_settings, "news_translation_max_articles_per_run", 120)))
    resolved_batch = max(1, int(batch_size if batch_size is not None else getattr(active_settings, "news_translation_batch_size", 20)))
    resolved_days = max(1, int(lookback_days if lookback_days is not None else getattr(active_settings, "news_translation_lookback_days", 7)))
    horizon_days = max(1, int(getattr(active_settings, "sentiment_horizon_days", 5)))
    cutoff = datetime.now(timezone.utc) - timedelta(days=resolved_days)

    rows = (
        session.query(NewsProcessed, NewsRaw, NewsSentimentV2.reasoning_json)
        .join(NewsRaw, NewsProcessed.raw_id == NewsRaw.id)
        .outerjoin(
            NewsSentimentV2,
            (NewsSentimentV2.news_processed_id == NewsProcessed.id)
            & (NewsSentimentV2.horizon_days == horizon_days),
        )
        .filter(
            NewsRaw.published_at >= cutoff,
            NewsProcessed.duplicate_of_id.is_(None),
            NewsProcessed.translations_json.is_(None),
            or_(NewsProcessed.language.is_(None), NewsProcessed.language != "tr"),
        )
        .order_by(NewsRaw.published_at.desc(), NewsProcessed.id.desc())
        .limit(resolved_max)
        .all()
    )

    # Self-heal recent translated rows whose reasoning was left verbatim in English or dropped.
    remaining_budget = resolved_max - len(rows)
    if remaining_budget > 0:
        recent_translated = (
            session.query(NewsProcessed, NewsRaw, NewsSentimentV2.reasoning_json)
            .join(NewsRaw, NewsProcessed.raw_id == NewsRaw.id)
            .join(
                NewsSentimentV2,
                (NewsSentimentV2.news_processed_id == NewsProcessed.id)
                & (NewsSentimentV2.horizon_days == horizon_days),
            )
            .filter(
                NewsRaw.published_at >= cutoff,
                NewsProcessed.duplicate_of_id.is_(None),
                NewsProcessed.translations_json.isnot(None),
                NewsSentimentV2.reasoning_json.isnot(None),
                or_(NewsProcessed.language.is_(None), NewsProcessed.language != "tr"),
            )
            .order_by(NewsRaw.published_at.desc(), NewsProcessed.id.desc())
            .limit(max(resolved_max * 2, 200))
            .all()
        )
        repaired_candidates = 0
        for processed, raw, reasoning_json in recent_translated:
            if repaired_candidates >= remaining_budget:
                break
            src_reasoning = _extract_reasoning_text(reasoning_json)
            if not src_reasoning:
                continue
            existing_tr = (parse_news_translations(processed.translations_json) or {}).get("tr")
            if existing_tr is None or _is_untranslated_copy(src_reasoning, existing_tr.get("reasoning")):
                rows.append((processed, raw, reasoning_json))
                repaired_candidates += 1
        if repaired_candidates > 0:
            logger.info(
                "Queued %d recent news rows with untranslated/missing TR reasoning for repair",
                repaired_candidates,
            )

    stats["candidate_count"] = len(rows)
    if not rows:
        stats["skipped_reason"] = "no_candidates"
        return stats

    providers_used: list[str] = []
    for start in range(0, len(rows), resolved_batch):
        chunk = rows[start : start + resolved_batch]
        batch_payload: list[dict[str, Any]] = []
        row_by_id: dict[int, NewsProcessed] = {}
        dup_desc_ids: set[int] = set()

        for processed, raw, reasoning_json in chunk:
            item_id = int(processed.id)
            title = str(raw.title or "").strip()[:500]
            if not title:
                continue
            raw_desc = str(raw.description or "").strip()[:500]
            desc_to_send: Optional[str] = None
            if raw_desc:
                if raw_desc.lower() == title.lower():
                    dup_desc_ids.add(item_id)
                else:
                    desc_to_send = raw_desc
            reasoning_text = _extract_reasoning_text(reasoning_json)
            row_by_id[item_id] = processed
            batch_payload.append(
                {
                    "id": item_id,
                    "title": title,
                    "description": desc_to_send,
                    "reasoning": reasoning_text,
                }
            )

        if not batch_payload:
            continue

        stats["batches_attempted"] += 1
        translated_map, provider = await _translate_batch_to_tr(batch_payload, active_settings)
        if not translated_map:
            logger.warning(
                "Stopping news TR translation after batch %d failed across all providers",
                stats["batches_attempted"],
            )
            break

        batch_written = 0
        for item_id, tr_entry in translated_map.items():
            processed = row_by_id.get(item_id)
            if processed is None:
                continue
            if item_id in dup_desc_ids and not tr_entry.get("description"):
                tr_entry = {**tr_entry, "description": tr_entry["title"]}
            processed.translations_json = _merge_locale_json(
                processed.translations_json,
                "tr",
                tr_entry,
            )
            batch_written += 1

        if batch_written > 0:
            session.commit()
            stats["translated_count"] += batch_written
            stats["batches_succeeded"] += 1
            if provider and provider not in providers_used:
                providers_used.append(provider)

    if providers_used:
        stats["provider_used"] = ",".join(providers_used)
    return stats
