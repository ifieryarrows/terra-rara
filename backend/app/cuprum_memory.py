"""Hybrid cache-first, rate-limited Cuprum historical-date explanation engine.

Lookup hierarchy for ``explain_cuprum_date``:
1. Precomputed ``AICommentary`` ``memory_notes`` (0 ms, already generated in Stage 6).
2. Persistent ``CuprumDateNote`` DB cache (0 ms, survives restarts).
3. On-demand fast LLM call via ``gemini-3.5-flash-lite`` (with ``gemini-3.1-flash-lite`` ->
   ``gemini-3-flash-preview`` -> OpenRouter free Gemma 4 fallback), strictly DB-grounded
   on weekday ``PriceBar`` OHLCV + ±24h ``NewsRaw``/``NewsArticle`` headlines.
4. Deterministic fail-open note when rate-limited, unconfigured, or all LLM providers fail.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import deque
from datetime import date as date_cls, datetime, time as dt_time, timedelta, timezone
from typing import Any, Optional

from sqlalchemy.exc import IntegrityError

from .commentary import (
    _clean_json_content,
    _clean_memory_note,
    _extract_chat_message_content,
    _looks_like_structured_blob,
    _repair_json_string,
    get_commentary_from_db,
)
from .gemini_client import (
    GeminiError,
    create_gemini_json_completion,
    get_configured_gemini_key,
)
from .models import CuprumDateNote, NewsArticle, NewsRaw, PriceBar, TFTPredictionSnapshot
from .openrouter_client import create_chat_completion, get_configured_api_keys
from .settings import Settings, get_settings

logger = logging.getLogger(__name__)

_IP_WINDOW_SECONDS = 600.0
_IP_MAX_REQUESTS = 6
_GLOBAL_DAILY_MAX = 40
_CACHE_SOURCE_MODE = "llm_v2_5d"

_ip_hits: dict[str, deque[float]] = {}
_daily_bucket: dict[str, Any] = {"day": "", "count": 0}


def reset_rate_limit_state() -> None:
    """Clear in-memory rate-limit counters (intended for unit tests)."""
    _ip_hits.clear()
    _daily_bucket["day"] = ""
    _daily_bucket["count"] = 0


def _allow_llm_call(client_ip: str, *, now_ts: Optional[float] = None, now_utc: Optional[datetime] = None) -> bool:
    """Return True and consume one slot if both per-IP and global daily caps allow."""
    ts = float(now_ts if now_ts is not None else time.monotonic())
    utc = now_utc or datetime.now(timezone.utc)
    today_key = utc.date().isoformat()
    if _daily_bucket["day"] != today_key:
        _daily_bucket["day"] = today_key
        _daily_bucket["count"] = 0
    if int(_daily_bucket["count"]) >= _GLOBAL_DAILY_MAX:
        return False

    ip_key = (client_ip or "unknown").strip()[:64] or "unknown"
    dq = _ip_hits.setdefault(ip_key, deque())
    cutoff = ts - _IP_WINDOW_SECONDS
    while dq and dq[0] <= cutoff:
        dq.popleft()
    if len(dq) >= _IP_MAX_REQUESTS:
        return False

    dq.append(ts)
    _daily_bucket["count"] = int(_daily_bucket["count"]) + 1
    if len(_ip_hits) > 512:
        stale = [k for k, v in _ip_hits.items() if not v or v[-1] <= cutoff]
        for k in stale:
            _ip_hits.pop(k, None)
    return True


def _validate_target_date(target_date_str: str) -> tuple[str, date_cls]:
    raw = str(target_date_str or "").strip()[:10]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        raise ValueError("date must use YYYY-MM-DD format")
    parsed = date_cls.fromisoformat(raw)
    today = datetime.now(timezone.utc).date()
    if parsed > today + timedelta(days=1):
        raise ValueError("date cannot be in the future")
    if parsed < today - timedelta(days=365):
        raise ValueError("date must be within the last 365 days")
    return raw, parsed


def _compute_session_returns(
    session,
    symbol: str,
    target_date_str: str,
) -> tuple[Optional[float], Optional[float]]:
    """Compute weekday-only (return_1d_pct, return_5d_pct) for one session, failing open."""
    try:
        parsed_date = date_cls.fromisoformat(target_date_str)
        start_dt = datetime.combine(parsed_date - timedelta(days=35), dt_time.min, tzinfo=timezone.utc)
        end_dt = datetime.combine(parsed_date + timedelta(days=1), dt_time.max, tzinfo=timezone.utc)
        bars = (
            session.query(PriceBar)
            .filter(PriceBar.symbol == symbol, PriceBar.date >= start_dt, PriceBar.date <= end_dt)
            .order_by(PriceBar.date.asc())
            .all()
        )
        weekday_bars = []
        idx_by_date: dict[str, int] = {}
        for bar in bars:
            b_dt = getattr(bar, "date", None)
            if b_dt is None:
                continue
            b_date = b_dt.date() if isinstance(b_dt, datetime) else b_dt
            if b_date.weekday() >= 5:
                continue
            idx_by_date[b_date.isoformat()] = len(weekday_bars)
            weekday_bars.append(bar)

        idx = idx_by_date.get(target_date_str)
        if idx is None:
            return None, None
        close_px = getattr(weekday_bars[idx], "close", None)
        if not (isinstance(close_px, (int, float)) and math.isfinite(float(close_px)) and float(close_px) > 0):
            return None, None
        c_val = float(close_px)
        ret1: Optional[float] = None
        ret5: Optional[float] = None
        if idx > 0:
            prev_close = getattr(weekday_bars[idx - 1], "close", None)
            if isinstance(prev_close, (int, float)) and math.isfinite(float(prev_close)) and float(prev_close) > 0:
                ret1 = round((c_val / float(prev_close) - 1.0) * 100.0, 2)
        if idx >= 5:
            close_5d = getattr(weekday_bars[idx - 5], "close", None)
            if isinstance(close_5d, (int, float)) and math.isfinite(float(close_5d)) and float(close_5d) > 0:
                ret5 = round((c_val / float(close_5d) - 1.0) * 100.0, 2)
        return ret1, ret5
    except Exception as exc:
        logger.debug("Cuprum session return lookup failed open for %s %s: %s", symbol, target_date_str, exc)
        return None, None


def build_single_date_context(session, symbol: str, target_date_str: str) -> dict[str, Any]:
    """Assemble strictly DB-backed OHLCV, ±24h news headlines, and attention share for one session."""
    parsed_date = date_cls.fromisoformat(target_date_str)
    start_dt = datetime.combine(parsed_date - timedelta(days=35), dt_time.min, tzinfo=timezone.utc)
    end_dt = datetime.combine(parsed_date + timedelta(days=1), dt_time.max, tzinfo=timezone.utc)

    ctx: dict[str, Any] = {"headlines": [], "headline_count": 0}
    try:
        bars = (
            session.query(PriceBar)
            .filter(PriceBar.symbol == symbol, PriceBar.date >= start_dt, PriceBar.date <= end_dt)
            .order_by(PriceBar.date.asc())
            .all()
        )
        weekday_bars = []
        idx_by_date: dict[str, int] = {}
        for bar in bars:
            b_dt = getattr(bar, "date", None)
            if b_dt is None:
                continue
            b_date = b_dt.date() if isinstance(b_dt, datetime) else b_dt
            if b_date.weekday() >= 5:
                continue
            idx_by_date[b_date.isoformat()] = len(weekday_bars)
            weekday_bars.append(bar)

        idx = idx_by_date.get(target_date_str)
        if idx is not None:
            bar = weekday_bars[idx]
            close_px = getattr(bar, "close", None)
            if isinstance(close_px, (int, float)) and math.isfinite(float(close_px)) and float(close_px) > 0:
                c_val = float(close_px)
                ctx["close"] = round(c_val, 4)
                if idx > 0:
                    prev_close = getattr(weekday_bars[idx - 1], "close", None)
                    if isinstance(prev_close, (int, float)) and math.isfinite(float(prev_close)) and float(prev_close) > 0:
                        ctx["return_1d_pct"] = round((c_val / float(prev_close) - 1.0) * 100.0, 2)
                if idx >= 5:
                    close_5d = getattr(weekday_bars[idx - 5], "close", None)
                    if isinstance(close_5d, (int, float)) and math.isfinite(float(close_5d)) and float(close_5d) > 0:
                        ctx["return_5d_pct"] = round((c_val / float(close_5d) - 1.0) * 100.0, 2)
                closes_20 = [
                    float(getattr(prev, "close", 0.0))
                    for prev in weekday_bars[max(0, idx - 19) : idx + 1]
                    if isinstance(getattr(prev, "close", None), (int, float))
                    and math.isfinite(float(getattr(prev, "close", 0.0)))
                    and float(getattr(prev, "close", 0.0)) > 0
                ]
                if len(closes_20) >= 15:
                    sma20 = sum(closes_20) / len(closes_20)
                    if sma20 > 0:
                        ctx["dist_sma20_pct"] = round((c_val / sma20 - 1.0) * 100.0, 2)
                ctx["horizon"] = "5d_weekly"
                high_px = getattr(bar, "high", None)
                low_px = getattr(bar, "low", None)
                if (
                    isinstance(high_px, (int, float))
                    and isinstance(low_px, (int, float))
                    and math.isfinite(float(high_px))
                    and math.isfinite(float(low_px))
                    and float(high_px) >= float(low_px) > 0
                ):
                    ctx["intraday_range_pct"] = round(((float(high_px) - float(low_px)) / c_val) * 100.0, 2)
                vol_px = getattr(bar, "volume", None)
                if isinstance(vol_px, (int, float)) and math.isfinite(float(vol_px)) and float(vol_px) > 0:
                    prev_vols = [
                        float(getattr(prev, "volume", 0.0))
                        for prev in weekday_bars[max(0, idx - 20) : idx]
                        if isinstance(getattr(prev, "volume", None), (int, float))
                        and math.isfinite(float(getattr(prev, "volume", 0.0)))
                        and float(getattr(prev, "volume", 0.0)) > 0
                    ]
                    if prev_vols:
                        avg_vol = sum(prev_vols) / len(prev_vols)
                        if avg_vol > 0:
                            ctx["vol_ratio"] = round(float(vol_px) / avg_vol, 2)
    except Exception as exc:
        logger.debug("Cuprum date bar lookup failed open for %s %s: %s", symbol, target_date_str, exc)

    try:
        win_start = datetime.combine(parsed_date, dt_time.min, tzinfo=timezone.utc) - timedelta(hours=24)
        win_end = datetime.combine(parsed_date, dt_time.max, tzinfo=timezone.utc) + timedelta(hours=24)
        rows = (
            session.query(NewsRaw)
            .filter(NewsRaw.published_at >= win_start, NewsRaw.published_at <= win_end)
            .order_by(NewsRaw.published_at.desc())
            .limit(16)
            .all()
        )
        if not rows:
            rows = (
                session.query(NewsArticle)
                .filter(NewsArticle.published_at >= win_start, NewsArticle.published_at <= win_end)
                .order_by(NewsArticle.published_at.desc())
                .limit(16)
                .all()
            )
        headlines: list[str] = []
        seen: set[str] = set()
        for row in rows:
            title = str(getattr(row, "title", "") or "").strip()
            if not title:
                continue
            norm = title.casefold()
            if norm in seen:
                continue
            seen.add(norm)
            headlines.append(title[:140])
            if len(headlines) >= 4:
                break
        ctx["headlines"] = headlines
        ctx["headline_count"] = len(headlines)
    except Exception as exc:
        logger.debug("Cuprum date news lookup failed open for %s %s: %s", symbol, target_date_str, exc)

    try:
        snap = (
            session.query(TFTPredictionSnapshot)
            .filter(TFTPredictionSnapshot.symbol == symbol)
            .order_by(TFTPredictionSnapshot.generated_at.desc())
            .first()
        )
        explain = getattr(snap, "explain_json", None) if snap is not None else None
        if isinstance(explain, dict):
            series = (explain.get("attention") or {}).get("series")
            if isinstance(series, list):
                for point in series:
                    if isinstance(point, dict) and str(point.get("date") or "")[:10] == target_date_str:
                        w = point.get("weight")
                        if isinstance(w, (int, float)) and math.isfinite(float(w)):
                            ctx["attention_weight_pct"] = round(float(w) * 100.0, 1)
                        break
    except Exception as exc:
        logger.debug("Cuprum date attention lookup failed open for %s %s: %s", symbol, target_date_str, exc)

    return ctx


def _build_deterministic_date_note(date_str: str, locale: str, ctx: dict[str, Any]) -> str:
    ret = ctx.get("return_1d_pct")
    ret5 = ctx.get("return_5d_pct")
    rng = ctx.get("intraday_range_pct")
    vol_ratio = ctx.get("vol_ratio")
    headlines = ctx.get("headlines") or []
    lead = str(headlines[0]).strip() if headlines else ""

    if locale == "tr":
        parts: list[str] = []
        if isinstance(ret, (int, float)):
            verb = "yükseldi" if ret > 0.05 else ("geriledi" if ret < -0.05 else "yatay seyretti")
            if isinstance(ret5, (int, float)):
                parts.append(f"5 günlük %{ret5:+.2f} trendi içinde {date_str} seansında bakır %{ret:+.2f} ile {verb}")
            else:
                parts.append(f"{date_str} seansında bakır %{ret:+.2f} ile {verb}")
        else:
            parts.append(f"{date_str} seansı model hafızasında dikkat çeken bir gün olarak yer aldı")
        details: list[str] = []
        if isinstance(rng, (int, float)):
            details.append(f"gün içi %{rng:.1f} salınım")
        if isinstance(vol_ratio, (int, float)):
            details.append(f"{vol_ratio:.2f}x hacim")
        head = f"{parts[0]} ({', '.join(details)})." if details else f"{parts[0]}."
        if lead:
            return f"{head} Yakın dönem başlığı: “{lead[:120]}”."
        return head

    parts = []
    if isinstance(ret, (int, float)):
        verb = "advanced" if ret > 0.05 else ("slipped" if ret < -0.05 else "held flat")
        if isinstance(ret5, (int, float)):
            parts.append(f"Within a {ret5:+.2f}% 5-day move, copper {verb} {ret:+.2f}% on {date_str}")
        else:
            parts.append(f"On {date_str}, copper {verb} {ret:+.2f}%")
    else:
        parts.append(f"My coils kept {date_str} marked inside the encoder memory window")
    details = []
    if isinstance(rng, (int, float)):
        details.append(f"{rng:.1f}% intraday swing")
    if isinstance(vol_ratio, (int, float)):
        details.append(f"{vol_ratio:.2f}x avg volume")
    head = f"{parts[0]} ({', '.join(details)})." if details else f"{parts[0]}."
    if lead:
        return f'{head} Nearby wire headline: "{lead[:120]}".'
    return head


def _lookup_precomputed_note(session, symbol: str, date_str: str, locale: str) -> Optional[str]:
    try:
        comm = get_commentary_from_db(session, symbol)
    except Exception:
        return None
    if not isinstance(comm, dict):
        return None
    if locale == "tr":
        tr_notes = (((comm.get("translations") or {}).get("tr") or {}).get("cuprum_daily") or {}).get("memory_notes")
        if isinstance(tr_notes, dict):
            note = tr_notes.get(date_str)
            if isinstance(note, str) and note.strip():
                return note.strip()
    en_notes = (((comm.get("companion_state") or {}).get("cuprum_daily") or {}).get("memory_notes"))
    if locale == "en" and isinstance(en_notes, dict):
        note = en_notes.get(date_str)
        if isinstance(note, str) and note.strip():
            return note.strip()
    return None


def _parse_llm_note(raw_text: str) -> Optional[str]:
    cleaned = _clean_json_content(raw_text)
    if not cleaned:
        return None
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        try:
            parsed = json.loads(_repair_json_string(cleaned))
        except Exception:
            return None
    if not isinstance(parsed, dict):
        return None
    raw_note = parsed.get("note")
    if not isinstance(raw_note, str) or _looks_like_structured_blob(raw_note):
        return None
    return _clean_memory_note(raw_note, max_len=240)


async def _generate_note_via_llm(
    date_str: str,
    locale: str,
    ctx: dict[str, Any],
    settings: Settings,
) -> tuple[Optional[str], Optional[str]]:
    lang_label = "natural, fluent Turkish (Bakır, arz kesintisi, stok çekilişi — never Copper'un)" if locale == "tr" else "natural, concise English"
    system_prompt = (
        f"You are Cuprum, CopperMind's calm, observant copper-market companion.\n"
        f"Write in {lang_label}.\n"
        'Return ONLY strict JSON: {"note": "<1-2 concise sentences, max 220 chars>"}.\n'
        "This session sits inside the 5-day (weekly) TFT-ASRO model's memory window. "
        "Anchor every explanation in BOTH the 5-day weekly context (return_5d_pct, dist_sma20_pct when present) "
        "AND that single session's move (return_1d_pct, intraday_range_pct, vol_ratio) plus ±24h headlines.\n"
        "Strict sign-consistency rule: NEVER contradict the sign of return_1d_pct or return_5d_pct. "
        "If return_5d_pct is positive while return_1d_pct is negative (or vice versa), explicitly frame the session "
        "as a pullback/pause inside a 5-day advance (or a bounce inside a 5-day decline) — never claim prices rose "
        "on a negative return_1d_pct session just because a headline sounds bullish.\n"
        "Never invent events not listed. Never quote dollar price targets ($/lb). "
        "Never echo raw field labels like 'return_1d_pct', 'return_5d_pct', 'dist_sma20_pct', 'vol_ratio', 'horizon', or 'headlines:'."
    )
    user_payload = {"date": date_str, "locale": locale, **ctx}
    user_prompt = json.dumps(user_payload, ensure_ascii=False)

    gemini_key = get_configured_gemini_key(settings)
    if gemini_key:
        models = list(
            getattr(settings, "gemini_news_translation_models_list", None)
            or ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"]
        )
        for cand_model in models:
            try:
                content, _ = await create_gemini_json_completion(
                    system_prompt,
                    user_prompt,
                    model=cand_model,
                    temperature=0.2,
                    max_output_tokens=1024,
                    timeout_seconds=15.0,
                    settings=settings,
                )
                note = _parse_llm_note(content)
                if note:
                    return note, f"gemini:{cand_model}"
            except GeminiError as exc:
                logger.warning("Cuprum explain-date Gemini (%s) failed [%s]: %s", cand_model, exc.category, exc)
                if exc.category == "auth":
                    break
            except Exception as exc:
                logger.warning("Cuprum explain-date Gemini (%s) failed: %s", cand_model, exc)

    openrouter_keys = get_configured_api_keys(settings)
    if not openrouter_keys:
        return None, None
    primary_or = getattr(settings, "resolved_translation_model", None) or "google/gemma-4-31b-it:free"
    try:
        data = await create_chat_completion(
            api_keys=openrouter_keys,
            model=primary_or,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=512,
            temperature=0.2,
            timeout_seconds=18.0,
            max_retries=0,
            rpm=getattr(settings, "openrouter_rpm", 12),
            fallback_models=[],
            chain_deadline_seconds=25.0,
            response_format={"type": "json_object"},
            extra_payload={"reasoning": {"enabled": False, "exclude": True}},
            referer="https://copper-mind.vercel.app",
            title="CopperMind Cuprum Explain Date",
        )
        content = _extract_chat_message_content(data)
        if content:
            note = _parse_llm_note(content)
            if note:
                used = (data.get("_coppermind") or {}).get("actual_model") or primary_or
                return note, f"openrouter:{used}"
    except Exception as exc:
        logger.warning("Cuprum explain-date OpenRouter fallback failed: %s", exc)
    return None, None


async def explain_cuprum_date(
    session,
    *,
    symbol: str,
    target_date_str: str,
    locale: str = "en",
    client_ip: str = "unknown",
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Resolve an explanation for a historical copper session using cache-first hybrid A+B flow."""
    date_str, _ = _validate_target_date(target_date_str)
    loc = "tr" if str(locale or "en").lower().startswith("tr") else "en"
    active_settings = settings or get_settings()

    # Tier 1: precomputed Stage-6 AICommentary memory_notes (0 ms, zero LLM calls)
    precomputed = _lookup_precomputed_note(session, symbol, date_str, loc)
    if precomputed:
        ret1, ret5 = _compute_session_returns(session, symbol, date_str)
        return {
            "symbol": symbol,
            "date": date_str,
            "locale": loc,
            "note": precomputed,
            "source": "precomputed",
            "cached": True,
            "price_return_1d_pct": ret1,
            "price_return_5d_pct": ret5,
            "headline_count": 0,
            "model_name": None,
            "rate_limited": False,
        }

    # Tier 2: persistent DB cache from prior v2 (5D+1D) on-demand calls (0 ms)
    cached_row = (
        session.query(CuprumDateNote)
        .filter(
            CuprumDateNote.symbol == symbol,
            CuprumDateNote.target_date == date_str,
            CuprumDateNote.locale == loc,
        )
        .first()
    )
    if cached_row is not None and cached_row.note and cached_row.source_mode == _CACHE_SOURCE_MODE:
        ret1 = cached_row.price_return_1d_pct
        ret5 = cached_row.price_return_5d_pct
        if ret5 is None:
            computed_ret1, computed_ret5 = _compute_session_returns(session, symbol, date_str)
            dirty = False
            if computed_ret5 is not None:
                cached_row.price_return_5d_pct = computed_ret5
                ret5 = computed_ret5
                dirty = True
            if ret1 is None and computed_ret1 is not None:
                cached_row.price_return_1d_pct = computed_ret1
                ret1 = computed_ret1
                dirty = True
            if dirty:
                try:
                    session.commit()
                except Exception as exc:
                    session.rollback()
                    logger.warning(
                        "Failed to backfill returns for CuprumDateNote %s %s (%s): %s",
                        symbol,
                        date_str,
                        loc,
                        exc,
                    )
        return {
            "symbol": symbol,
            "date": date_str,
            "locale": loc,
            "note": cached_row.note,
            "source": "db_cache",
            "cached": True,
            "price_return_1d_pct": ret1,
            "price_return_5d_pct": ret5,
            "headline_count": int(cached_row.headline_count or 0),
            "model_name": cached_row.model_name,
            "rate_limited": False,
        }

    # Assemble strictly DB-only context (PriceBar + ±24h NewsRaw + explain attention share)
    ctx = build_single_date_context(session, symbol, date_str)
    has_provider = bool(get_configured_gemini_key(active_settings) or get_configured_api_keys(active_settings))
    if not has_provider:
        return {
            "symbol": symbol,
            "date": date_str,
            "locale": loc,
            "note": _build_deterministic_date_note(date_str, loc, ctx),
            "source": "deterministic_fallback",
            "cached": False,
            "price_return_1d_pct": ctx.get("return_1d_pct"),
            "price_return_5d_pct": ctx.get("return_5d_pct"),
            "headline_count": int(ctx.get("headline_count") or 0),
            "model_name": None,
            "rate_limited": False,
        }

    if not _allow_llm_call(client_ip):
        return {
            "symbol": symbol,
            "date": date_str,
            "locale": loc,
            "note": _build_deterministic_date_note(date_str, loc, ctx),
            "source": "deterministic_fallback",
            "cached": False,
            "price_return_1d_pct": ctx.get("return_1d_pct"),
            "price_return_5d_pct": ctx.get("return_5d_pct"),
            "headline_count": int(ctx.get("headline_count") or 0),
            "model_name": None,
            "rate_limited": True,
        }

    note, model_name = await _generate_note_via_llm(date_str, loc, ctx, active_settings)
    if note:
        try:
            if cached_row is not None:
                cached_row.note = note
                cached_row.price_return_1d_pct = ctx.get("return_1d_pct")
                cached_row.price_return_5d_pct = ctx.get("return_5d_pct")
                cached_row.headline_count = int(ctx.get("headline_count") or 0)
                cached_row.source_mode = _CACHE_SOURCE_MODE
                cached_row.model_name = model_name
                cached_row.created_at = datetime.now(timezone.utc)
            else:
                row = CuprumDateNote(
                    symbol=symbol,
                    target_date=date_str,
                    locale=loc,
                    note=note,
                    price_return_1d_pct=ctx.get("return_1d_pct"),
                    price_return_5d_pct=ctx.get("return_5d_pct"),
                    headline_count=int(ctx.get("headline_count") or 0),
                    source_mode=_CACHE_SOURCE_MODE,
                    model_name=model_name,
                )
                session.add(row)
            session.commit()
        except IntegrityError:
            session.rollback()
        except Exception as exc:
            session.rollback()
            logger.warning("Failed to cache CuprumDateNote for %s %s (%s): %s", symbol, date_str, loc, exc)
        return {
            "symbol": symbol,
            "date": date_str,
            "locale": loc,
            "note": note,
            "source": "llm",
            "cached": False,
            "price_return_1d_pct": ctx.get("return_1d_pct"),
            "price_return_5d_pct": ctx.get("return_5d_pct"),
            "headline_count": int(ctx.get("headline_count") or 0),
            "model_name": model_name,
            "rate_limited": False,
        }

    return {
        "symbol": symbol,
        "date": date_str,
        "locale": loc,
        "note": _build_deterministic_date_note(date_str, loc, ctx),
        "source": "deterministic_fallback",
        "cached": False,
        "price_return_1d_pct": ctx.get("return_1d_pct"),
        "price_return_5d_pct": ctx.get("return_5d_pct"),
        "headline_count": int(ctx.get("headline_count") or 0),
        "model_name": None,
        "rate_limited": False,
    }
