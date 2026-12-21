"""Exogenous Catalyst & Narrative Shock Radar (0-72h) from NewsSentimentV2.

Runs in **one single lightweight SQL query** over trailing 34 calendar days
(~20+ weekday baseline sessions) with zero extra LLM calls and zero dependency
on disabled ``news_embeddings`` tables:

1. Multi-source corroborated ``event_type`` clusters over the active 0-72h window
2. Weekday-filtered cross-publisher breadth burst (``publisher_burst_z``)
3. Weekday-filtered cross-article sentiment disagreement (``sentiment_dispersion_z``)
4. Volume-invariant crowded bull exhaustion guard on ``supply_disruption``
   share surges (``supply_share_z`` / ``exhaustion_warning``)
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
from sqlalchemy import case
from sqlalchemy.orm import Session

from app.models import NewsProcessed, NewsRaw, NewsSentimentV2
from app.settings import get_settings

logger = logging.getLogger(__name__)

_IGNORED_EVENT_TYPES: frozenset[str] = frozenset({"non_copper", "mixed_unclear", ""})
_MIN_BASELINE_DAYS: int = 7
_BASELINE_WEEKDAYS: int = 20
_QUERY_LOOKBACK_DAYS: int = 34
_EXHAUSTION_MESSAGE: str = (
    "Supply-disruption headlines are crowded relative to recent baseline — "
    "historically linked to elevated two-way volatility and sell-the-news "
    "pullback risk rather than clean bullish continuation."
)

EVENT_TYPE_LABELS: dict[str, str] = {
    "supply_disruption": "Supply Disruption",
    "supply_expansion": "Supply Expansion",
    "demand_increase": "Demand Surge",
    "demand_decrease": "Demand Contraction",
    "inventory_draw": "Inventory Draw",
    "inventory_build": "Inventory Build",
    "policy_support": "Policy / Stimulus Support",
    "policy_drag": "Policy / Tariff Drag",
    "macro_usd_up": "USD Tightening",
    "macro_usd_down": "USD Easing",
    "cost_push": "Smelter / Cost Push",
}


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_source_from_fields(
    publisher: Any,
    raw_payload: Any,
    source: Any,
) -> str:
    """Extract canonical publisher/source string for distinct-source counting."""
    if isinstance(publisher, str) and publisher.strip():
        return publisher.strip()
    if isinstance(raw_payload, dict):
        src = raw_payload.get("source")
        if isinstance(src, dict):
            name = src.get("name") or src.get("id")
            if isinstance(name, str) and name.strip():
                return name.strip()
        elif isinstance(src, str) and src.strip():
            return src.strip()
    if isinstance(source, str) and source.strip():
        return source.strip()
    return "unknown"


def _empty_baseline_signals() -> dict[str, Any]:
    return {
        "narrative_shock_score": None,
        "publisher_burst_z": None,
        "sentiment_dispersion": None,
        "sentiment_dispersion_z": None,
        "supply_share_z": None,
    }


def _quiet_radar_payload(
    *,
    now: datetime,
    window_hours: int,
    active_window_hours: int,
    status: str = "QUIET",
    cone_override_warning: bool = False,
    cone_warning_message: Optional[str] = None,
    baseline_signals: Optional[dict[str, Any]] = None,
    volatility_risk_tier: str = "NORMAL",
    headline_regime: str = "QUIET",
    exhaustion_warning: bool = False,
    exhaustion_message: Optional[str] = None,
) -> dict[str, Any]:
    sig = baseline_signals or _empty_baseline_signals()
    return {
        "status": status,
        "cone_override_warning": bool(cone_override_warning),
        "cone_warning_message": cone_warning_message,
        "dominant_cluster": None,
        "active_clusters": [],
        "net_shock_balance": 0.0,
        "window_hours": int(window_hours),
        "active_window_hours": int(active_window_hours),
        "total_high_impact_articles": 0,
        "generated_at": now.isoformat(),
        "narrative_shock_score": sig.get("narrative_shock_score"),
        "publisher_burst_z": sig.get("publisher_burst_z"),
        "sentiment_dispersion": sig.get("sentiment_dispersion"),
        "sentiment_dispersion_z": sig.get("sentiment_dispersion_z"),
        "supply_share_z": sig.get("supply_share_z"),
        "volatility_risk_tier": volatility_risk_tier,
        "headline_regime": headline_regime,
        "exhaustion_warning": bool(exhaustion_warning),
        "exhaustion_message": exhaustion_message,
    }


def _derive_volatility_risk_tier(
    status: str,
    narrative_shock_score: Optional[float],
) -> str:
    if status == "CATALYST_ACTIVE" or (
        narrative_shock_score is not None and narrative_shock_score >= 0.65
    ):
        return "HIGH"
    if status == "WATCH" or (
        narrative_shock_score is not None and narrative_shock_score >= 0.45
    ):
        return "ELEVATED"
    return "NORMAL"


def _compute_baseline_signals(
    *,
    all_weekdays: set[date],
    pub_by_day: dict[date, set[str]],
    sent_by_day: dict[date, list[float]],
    copper_by_day: Counter[date],
    supply_by_day: Counter[date],
    window_start_date: date,
    now_date: date,
    active_pub_all: set[str],
    act_sent_72h: list[float],
    act_copper_72h: int,
    act_supply_72h: int,
    total_high_impact: int,
) -> dict[str, Any]:
    """Compute strictly causal weekday-aware publisher burst, dispersion, and supply share z-scores."""
    signals = _empty_baseline_signals()
    sorted_base_days = sorted(d for d in all_weekdays if d < window_start_date)[
        -_BASELINE_WEEKDAYS:
    ]
    active_weekdays = sorted(
        d for d in all_weekdays if window_start_date <= d <= now_date
    )

    # 1. Cross-publisher breadth burst (weekday baseline vs active weekday mean).
    base_pub_counts = [
        float(len(pub_by_day[d]))
        for d in sorted_base_days
        if pub_by_day.get(d)
    ]
    if len(base_pub_counts) >= _MIN_BASELINE_DAYS:
        act_pub_counts = [
            float(len(pub_by_day[d]))
            for d in active_weekdays
            if pub_by_day.get(d)
        ]
        if act_pub_counts:
            act_pub_mean = float(np.mean(act_pub_counts))
        elif active_pub_all:
            act_pub_mean = float(len(active_pub_all))
        else:
            act_pub_mean = 0.0
        mu_pub = float(np.mean(base_pub_counts))
        sd_pub = max(float(np.std(base_pub_counts)), 1.0)
        signals["publisher_burst_z"] = round(
            float(np.clip((act_pub_mean - mu_pub) / sd_pub, -5.0, 6.0)), 3
        )

    # 2. Cross-article sentiment disagreement (daily std of copper final_score).
    base_disps = [
        float(np.std(sent_by_day[d]))
        for d in sorted_base_days
        if len(sent_by_day.get(d, ())) >= 2
    ]
    act_disps = [
        float(np.std(sent_by_day[d]))
        for d in active_weekdays
        if len(sent_by_day.get(d, ())) >= 2
    ]
    if not act_disps and len(act_sent_72h) >= 2:
        act_disps = [float(np.std(act_sent_72h))]
    if len(base_disps) >= _MIN_BASELINE_DAYS and act_disps:
        disp_val = float(np.mean(act_disps))
        mu_disp = float(np.mean(base_disps))
        sd_disp = max(float(np.std(base_disps)), 0.05)
        signals["sentiment_dispersion"] = round(disp_val, 4)
        signals["sentiment_dispersion_z"] = round(
            float(np.clip((disp_val - mu_disp) / sd_disp, -5.0, 6.0)), 3
        )

    # 3. Volume-invariant supply-disruption share surge vs trailing weekday baseline.
    base_sup_shares = [
        float(supply_by_day[d]) / float(copper_by_day[d])
        for d in sorted_base_days
        if copper_by_day[d] >= 1
    ]
    act_sup_shares = [
        float(supply_by_day[d]) / float(copper_by_day[d])
        for d in active_weekdays
        if copper_by_day[d] >= 1
    ]
    if len(base_sup_shares) >= _MIN_BASELINE_DAYS and (act_sup_shares or act_copper_72h >= 1):
        act_sup_share = (
            float(np.mean(act_sup_shares))
            if act_sup_shares
            else float(act_supply_72h) / float(act_copper_72h)
        )
        mu_s = float(np.mean(base_sup_shares))
        sd_s = max(float(np.std(base_sup_shares)), 0.05)
        signals["supply_share_z"] = round(
            float(np.clip((act_sup_share - mu_s) / sd_s, -5.0, 6.0)), 3
        )

    # 4. Zero-learned-weight composite narrative shock score (validated H1+H2 AUC ~0.643).
    pub_z = signals["publisher_burst_z"]
    disp_z = signals["sentiment_dispersion_z"]
    hi_term = 1.15 * min(float(total_high_impact) / 6.0, 1.0)
    if pub_z is not None and disp_z is not None:
        logit = (
            0.35 * float(np.clip(pub_z, -3.0, 4.0))
            + 0.35 * float(np.clip(disp_z, -3.0, 4.0))
            + hi_term
            - 0.85
        )
        signals["narrative_shock_score"] = round(1.0 / (1.0 + math.exp(-logit)), 3)
    elif pub_z is not None:
        logit = 0.55 * float(np.clip(pub_z, -3.0, 4.0)) + hi_term - 0.85
        signals["narrative_shock_score"] = round(1.0 / (1.0 + math.exp(-logit)), 3)

    return signals


def build_catalyst_radar(
    session: Session,
    *,
    now: Optional[datetime] = None,
    window_hours: int = 72,
    active_window_hours: int = 24,
    horizon_days: Optional[int] = None,
    min_relevance: float = 0.70,
    min_abs_impact: float = 0.55,
    min_confidence: float = 0.50,
) -> dict[str, Any]:
    """Build deterministic 0-72h exogenous catalyst & narrative shock summary from NewsSentimentV2."""
    now_utc = _as_utc(now) or datetime.now(timezone.utc)
    if session is None:
        return _quiet_radar_payload(
            now=now_utc, window_hours=window_hours, active_window_hours=active_window_hours
        )

    if horizon_days is None:
        try:
            resolved_horizon = max(1, int(get_settings().sentiment_horizon_days))
        except Exception:
            resolved_horizon = 5
    else:
        resolved_horizon = max(1, int(horizon_days))

    window_start = now_utc - timedelta(hours=int(window_hours))
    future_cutoff = now_utc
    active_cutoff = now_utc - timedelta(hours=int(active_window_hours))
    query_start = min(window_start, now_utc - timedelta(days=_QUERY_LOOKBACK_DAYS))

    try:
        rows = (
            session.query(
                NewsRaw.published_at,
                NewsRaw.publisher,
                case((NewsRaw.published_at >= window_start, NewsRaw.raw_payload), else_=None),
                NewsRaw.source,
                case((NewsRaw.published_at >= window_start, NewsRaw.title), else_=None),
                case((NewsRaw.published_at >= window_start, NewsRaw.url), else_=None),
                case((NewsRaw.published_at >= window_start, NewsProcessed.canonical_title), else_=None),
                NewsSentimentV2.event_type,
                NewsSentimentV2.relevance_score,
                NewsSentimentV2.confidence_calibrated,
                NewsSentimentV2.impact_score_llm,
                NewsSentimentV2.final_score,
            )
            .join(NewsProcessed, NewsProcessed.id == NewsSentimentV2.news_processed_id)
            .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
            .filter(
                NewsRaw.published_at >= query_start,
                NewsRaw.published_at <= future_cutoff,
                NewsProcessed.duplicate_of_id.is_(None),
                NewsSentimentV2.horizon_days == resolved_horizon,
            )
            .all()
        )
    except Exception as exc:
        logger.warning("Catalyst radar DB query failed (fail-open to QUIET): %s", exc)
        return _quiet_radar_payload(
            now=now_utc, window_hours=window_hours, active_window_hours=active_window_hours
        )

    buckets: dict[str, list[dict[str, Any]]] = {}
    total_high_impact = 0

    all_weekdays: set[date] = set()
    pub_by_day: dict[date, set[str]] = {}
    sent_by_day: dict[date, list[float]] = {}
    copper_by_day: Counter[date] = Counter()
    supply_by_day: Counter[date] = Counter()

    active_pub_all: set[str] = set()
    act_sent_72h: list[float] = []
    act_copper_72h = 0
    act_supply_72h = 0

    for (
        pub_at,
        publisher,
        raw_payload,
        source,
        raw_title,
        url,
        canonical_title,
        event_type,
        rel_score,
        conf_score,
        llm_imp_raw,
        final_sc_raw,
    ) in rows:
        pub_dt = _as_utc(pub_at)
        if pub_dt is None or pub_dt > future_cutoff:
            continue

        source_display = _normalize_source_from_fields(publisher, raw_payload, source)
        source_key = source_display.lower()
        ev = str(event_type or "").strip().lower()
        rel = float(rel_score) if rel_score is not None and math.isfinite(float(rel_score)) else 0.0
        conf = (
            float(conf_score)
            if conf_score is not None and math.isfinite(float(conf_score))
            else 0.0
        )
        llm_imp = float(llm_imp_raw or 0.0)
        final_sc = float(final_sc_raw or 0.0)
        scores_finite = math.isfinite(llm_imp) and math.isfinite(final_sc)
        is_copper_rel = rel >= 0.50 and ev not in {"non_copper", ""}

        # Weekday-filtered baseline & active daily tracking (excludes Sat/Sun dilution).
        if pub_dt.weekday() < 5:
            d = pub_dt.date()
            all_weekdays.add(d)
            pub_by_day.setdefault(d, set()).add(source_key)
            if is_copper_rel:
                copper_by_day[d] += 1
                if ev == "supply_disruption":
                    supply_by_day[d] += 1
                if math.isfinite(final_sc):
                    sent_by_day.setdefault(d, []).append(final_sc)

        if pub_dt < window_start:
            continue

        # Active 0-72h tracking includes weekend wires so Monday morning catches Sunday shocks.
        active_pub_all.add(source_key)
        if is_copper_rel:
            act_copper_72h += 1
            if ev == "supply_disruption":
                act_supply_72h += 1
            if math.isfinite(final_sc):
                act_sent_72h.append(final_sc)

        # Active high-impact cluster filtering (exact v1 semantics).
        if rel < float(min_relevance) or conf < float(min_confidence):
            continue
        if ev in _IGNORED_EVENT_TYPES or ev not in EVENT_TYPE_LABELS:
            continue
        if not scores_finite:
            continue
        effective_imp = llm_imp if abs(llm_imp) >= abs(final_sc) else final_sc
        if max(abs(llm_imp), abs(final_sc)) < float(min_abs_impact):
            continue

        title = raw_title or canonical_title or ""
        total_high_impact += 1
        buckets.setdefault(ev, []).append(
            {
                "title": str(title),
                "publisher": source_display,
                "source_key": source_key,
                "published_at": pub_dt,
                "impact_score": effective_imp,
                "abs_impact": abs(effective_imp),
                "relevance": rel,
                "confidence": conf,
                "url": url,
                "is_24h": pub_dt >= active_cutoff,
            }
        )

    clusters: list[dict[str, Any]] = []
    for ev, items in buckets.items():
        n72 = len(items)
        n24 = sum(1 for x in items if x["is_24h"])
        distinct_sources = len({x["source_key"] for x in items})
        distinct_sources_24h = len({x["source_key"] for x in items if x["is_24h"]})

        weights = [max(x["relevance"] * x["confidence"], 0.1) for x in items]
        w_sum = sum(weights)
        avg_imp = sum(x["impact_score"] * w for x, w in zip(items, weights)) / max(w_sum, 1e-6)
        max_abs_imp = max(x["abs_impact"] for x in items)
        avg_rel = sum(x["relevance"] for x in items) / n72
        avg_conf = sum(x["confidence"] for x in items) / n72

        severity = min(
            1.0,
            0.45 * max_abs_imp
            + 0.25 * avg_rel
            + 0.15 * min(distinct_sources / 3.0, 1.0)
            + 0.15 * (1.0 if n24 > 0 else 0.4),
        )
        direction = "BULLISH" if avg_imp >= 0.0 else "BEARISH"
        label = EVENT_TYPE_LABELS.get(ev, ev.replace("_", " ").title())
        latest_dt = max(x["published_at"] for x in items)

        corroborated = (
            (n24 >= 2 and distinct_sources_24h >= 2 and abs(avg_imp) >= 0.60)
            or (n72 >= 3 and distinct_sources >= 2 and n24 >= 1 and abs(avg_imp) >= 0.65)
        )

        sorted_items = sorted(
            items, key=lambda x: (x["abs_impact"], x["published_at"]), reverse=True
        )
        top_headlines = [
            {
                "title": x["title"],
                "publisher": x["publisher"],
                "published_at": x["published_at"].isoformat(),
                "impact_score": round(float(x["impact_score"]), 3),
                "url": x["url"],
            }
            for x in sorted_items[:3]
        ]

        clusters.append(
            {
                "event_type": ev,
                "label": label,
                "direction": direction,
                "article_count_72h": n72,
                "article_count_24h": n24,
                "distinct_sources": distinct_sources,
                "avg_impact": round(float(avg_imp), 3),
                "max_abs_impact": round(float(max_abs_imp), 3),
                "avg_relevance": round(float(avg_rel), 3),
                "avg_confidence": round(float(avg_conf), 3),
                "severity_score": round(float(severity), 3),
                "corroborated": bool(corroborated),
                "latest_published_at": latest_dt.isoformat(),
                "top_headlines": top_headlines,
            }
        )

    clusters.sort(
        key=lambda c: (
            1 if c["corroborated"] else 0,
            c["severity_score"],
            c["article_count_24h"],
            c["article_count_72h"],
        ),
        reverse=True,
    )

    baseline_signals = _compute_baseline_signals(
        all_weekdays=all_weekdays,
        pub_by_day=pub_by_day,
        sent_by_day=sent_by_day,
        copper_by_day=copper_by_day,
        supply_by_day=supply_by_day,
        window_start_date=window_start.date(),
        now_date=now_utc.date(),
        active_pub_all=active_pub_all,
        act_sent_72h=act_sent_72h,
        act_copper_72h=act_copper_72h,
        act_supply_72h=act_supply_72h,
        total_high_impact=total_high_impact,
    )
    pub_burst_z = baseline_signals.get("publisher_burst_z")
    disp_z = baseline_signals.get("sentiment_dispersion_z")
    sup_share_z = baseline_signals.get("supply_share_z")
    shock_score = baseline_signals.get("narrative_shock_score")
    hi_supply_72h = len(buckets.get("supply_disruption", []))

    narrative_shift_detected = bool(
        (disp_z is not None and disp_z >= 1.5)
        or (pub_burst_z is not None and pub_burst_z >= 1.5)
        or (shock_score is not None and shock_score >= 0.65)
    )

    dominant: Optional[dict[str, Any]] = clusters[0] if clusters else None
    exhaustion_warning = bool(
        (hi_supply_72h >= 3 and sup_share_z is not None and sup_share_z >= 1.25)
        or (act_supply_72h >= 3 and sup_share_z is not None and sup_share_z >= 1.50)
        or (
            dominant is not None
            and dominant["corroborated"]
            and dominant["event_type"] == "supply_disruption"
            and sup_share_z is not None
            and sup_share_z >= 1.25
            and (pub_burst_z is None or pub_burst_z >= 0.25 or hi_supply_72h >= 5)
        )
    )
    exhaustion_message = _EXHAUSTION_MESSAGE if exhaustion_warning else None

    if not clusters:
        if exhaustion_warning:
            return _quiet_radar_payload(
                now=now_utc,
                window_hours=window_hours,
                active_window_hours=active_window_hours,
                status="WATCH",
                cone_override_warning=True,
                cone_warning_message=_EXHAUSTION_MESSAGE,
                baseline_signals=baseline_signals,
                volatility_risk_tier="HIGH"
                if (shock_score is not None and shock_score >= 0.65)
                else "ELEVATED",
                headline_regime="CROWDED_BULL_EXHAUSTION",
                exhaustion_warning=True,
                exhaustion_message=_EXHAUSTION_MESSAGE,
            )
        if narrative_shift_detected and shock_score is not None and shock_score >= 0.65:
            return _quiet_radar_payload(
                now=now_utc,
                window_hours=window_hours,
                active_window_hours=active_window_hours,
                status="WATCH",
                cone_override_warning=True,
                cone_warning_message=(
                    "Unusual cross-publisher burst and sentiment disagreement detected vs "
                    "20-day baseline — near-term 5D volatility risk is elevated."
                ),
                baseline_signals=baseline_signals,
                volatility_risk_tier="HIGH",
                headline_regime="NARRATIVE_SHIFT",
            )
        return _quiet_radar_payload(
            now=now_utc,
            window_hours=window_hours,
            active_window_hours=active_window_hours,
            baseline_signals=baseline_signals,
            volatility_risk_tier=_derive_volatility_risk_tier("QUIET", shock_score),
            headline_regime="NARRATIVE_SHIFT" if narrative_shift_detected else "QUIET",
        )

    top_clusters = clusters[:4]
    dominant = top_clusters[0]
    any_corroborated = any(c["corroborated"] for c in top_clusters)
    if any_corroborated:
        status = "CATALYST_ACTIVE"
        cone_override_warning = True
        cone_warning_message = (
            f"Active {dominant['label'].lower()} catalyst corroborated across "
            f"{dominant['distinct_sources']} sources — statistical 5D price cone may understate near-term gap risk."
        )
    else:
        status = "WATCH"
        cone_override_warning = False
        cone_warning_message = None

    if exhaustion_warning:
        headline_regime = "CROWDED_BULL_EXHAUSTION"
        if cone_override_warning and cone_warning_message:
            cone_warning_message = (
                f"{cone_warning_message} Watch for crowded-headline exhaustion / two-way whipsaw risk."
            )
        else:
            cone_override_warning = True
            cone_warning_message = exhaustion_message
    elif dominant["corroborated"] and dominant["direction"] == "BEARISH":
        headline_regime = "EXOGENOUS_BEAR_SHOCK"
    elif dominant["corroborated"]:
        headline_regime = "CORROBORATED_CATALYST"
    elif narrative_shift_detected:
        headline_regime = "NARRATIVE_SHIFT"
        if not cone_override_warning and shock_score is not None and shock_score >= 0.65:
            cone_override_warning = True
            cone_warning_message = (
                "Unusual cross-publisher burst and sentiment disagreement detected vs "
                "20-day baseline — near-term 5D volatility risk is elevated."
            )
    else:
        headline_regime = "QUIET"

    volatility_risk_tier = _derive_volatility_risk_tier(status, shock_score)

    sev_sum = sum(max(float(c.get("severity_score", 0.0)), 1e-4) for c in top_clusters)
    net_shock_balance = (
        sum(
            float(c.get("avg_impact", 0.0)) * max(float(c.get("severity_score", 0.0)), 1e-4)
            for c in top_clusters
        )
        / max(sev_sum, 1e-6)
    )

    return {
        "status": status,
        "cone_override_warning": cone_override_warning,
        "cone_warning_message": cone_warning_message,
        "dominant_cluster": dominant,
        "active_clusters": top_clusters,
        "net_shock_balance": round(float(net_shock_balance), 3),
        "window_hours": int(window_hours),
        "active_window_hours": int(active_window_hours),
        "total_high_impact_articles": int(total_high_impact),
        "generated_at": now_utc.isoformat(),
        "narrative_shock_score": shock_score,
        "publisher_burst_z": pub_burst_z,
        "sentiment_dispersion": baseline_signals.get("sentiment_dispersion"),
        "sentiment_dispersion_z": disp_z,
        "supply_share_z": sup_share_z,
        "volatility_risk_tier": volatility_risk_tier,
        "headline_regime": headline_regime,
        "exhaustion_warning": exhaustion_warning,
        "exhaustion_message": exhaustion_message,
    }
