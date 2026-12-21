"""
FastAPI application with /api prefix for all endpoints.

Endpoints:
- GET /api/analysis: Current analysis report
- GET /api/history: Historical price and sentiment data
- GET /api/health: System health check
"""

import logging
import json
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass

# Suppress httpx request logging to prevent API keys in URLs from appearing in logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, Depends, Header, BackgroundTasks, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from sqlalchemy import func, desc
from sqlalchemy.orm import Session

from app.db import init_db, SessionLocal, get_db_type
from app.models import NewsArticle, PriceBar, DailySentiment, DailySentimentV2, AnalysisSnapshot, NewsSentimentV2, NewsProcessed, NewsRaw, PipelineRunMetrics
from app.news_translation import parse_news_translations
from sqlalchemy import or_
from app.sentiment import classify_sentiment
from app.settings import get_settings
from app.lock import is_pipeline_locked
from app.instruments import (
    TARGET_SYMBOL,
    canonicalize_instrument_symbol,
    resolve_provider_symbol,
)
# NOTE: Faz 1 - API is snapshot-only, no report generation
# generate_analysis_report and save_analysis_snapshot are now worker-only
from app.schemas import (
    AnalysisReport,
    HistoryResponse,
    HistoryDataPoint,
    HealthResponse,
    ErrorResponse,
    ConsensusSignal,
    TFTModelSummaryResponse,
    BacktestReportResponse,
    NewsItem,
    NewsListResponse,
    NewsStatsResponse,
    NewsFinbertProbs,
    NewsSentimentBlock,
    CatalystRadarResponse,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# Lifespan Management
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    # Startup
    logger.info("Starting CopperMind API...")
    # yfinance uses lazy SQLite cookie/timezone caches. Configure them before
    # any endpoint (notably live-price) can initialize the default path on the
    # read-only Space filesystem.
    import yfinance as yf
    from app.heatmap import _configure_yfinance_cache

    yfinance_cache_dir = _configure_yfinance_cache(yf)
    logger.info("yfinance runtime cache configured: %s", yfinance_cache_dir)
    init_db()
    logger.info("Database initialized")
    
    # NOTE: Scheduler is NO LONGER started here.
    # Pipeline scheduling is now external (GitHub Actions cron).
    # This API only reads data and enqueues jobs.
    
    yield
    
    # Shutdown
    logger.info("Shutting down CopperMind API...")
    # Close Redis pool if initialized
    try:
        from adapters.queue.redis import close_redis_pool
        import asyncio
        asyncio.create_task(close_redis_pool())
    except ImportError:
        pass


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="CopperMind API",
    description="Copper market sentiment analysis and price prediction API",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

def _resolve_cors_origins() -> list[str]:
    settings = get_settings()
    origins = settings.cors_allowed_origins_list
    if "*" in origins and settings.environment.lower() in {"prod", "production"}:
        raise RuntimeError("CORS wildcard is forbidden in production")
    return origins


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=_resolve_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=6)

from app.long_term_routes import long_term_router

app.include_router(long_term_router)


# =============================================================================
# API Endpoints
# =============================================================================

def _load_cached_xgb_importance(session, symbol: str) -> list[dict]:
    """Load feature importance without running inference.

    The analysis endpoint is snapshot-only, but a snapshot can predate the
    feature-importance metadata or contain an empty list after a failed model
    metadata write. Prefer the DB copy and fall back to the model artifact
    written by the worker so the UI can still render the drivers.
    """
    from app.inference import load_cached_xgb_importance

    return load_cached_xgb_importance(session, symbol)

@app.get(
    "/api/analysis",
    response_model=AnalysisReport,
    responses={
        200: {"description": "Analysis report (may include quality_state for degraded modes)"},
        404: {"model": ErrorResponse, "description": "No snapshot available"},
    },
    summary="Get current analysis report (snapshot-only)",
    description="Returns the latest cached analysis snapshot. No live computation - all heavy work is done by the worker."
)
async def get_analysis(
    symbol: str = Query(default=TARGET_SYMBOL, description="Trading symbol")
):
    """
    Get current analysis report.
    
    SNAPSHOT-ONLY MODE (Faz 1):
    - Reads the latest snapshot from database
    - NO yfinance calls
    - NO model loading
    - NO feature building
    - All heavy computation is done by the worker pipeline
    
    Response includes quality_state:
    - "ok": Fresh snapshot available
    - "stale": Snapshot older than 36 hours
    - "missing": No snapshot found
    """
    STALE_THRESHOLD_HOURS = 36
    
    with SessionLocal() as session:
        # Get latest snapshot - any age
        snapshot = session.query(AnalysisSnapshot).filter(
            AnalysisSnapshot.symbol == symbol
        ).order_by(AnalysisSnapshot.generated_at.desc()).first()
        
        if snapshot is None:
            # No snapshot at all - return minimal response for UI compatibility
            from app.state_machines import ModelServingState, SnapshotQualityState
            logger.warning(f"No snapshot found for {symbol}")
            return {
                "symbol": symbol,
                "quality_state": SnapshotQualityState.MISSING.value,
                "model_state": ModelServingState.OFFLINE.value,
                "current_price": 0.0,
                "predicted_return": 0.0,
                "predicted_price": 0.0,
                "confidence_lower": 0.0,
                "confidence_upper": 0.0,
                "sentiment_index": 0.0,
                "sentiment_label": "Neutral",
                "top_influencers": [],
                "data_quality": {
                    "news_count_7d": 0,
                    "missing_days": 0,
                    "coverage_pct": 0,
                },
                "generated_at": None,
                "message": "No analysis available. Pipeline may not have run yet.",
            }
        
        # Calculate snapshot age and state via explicit state machine
        from app.state_machines import evaluate_xgb_snapshot_state
        now = datetime.now(timezone.utc)
        generated_at = snapshot.generated_at
        if generated_at.tzinfo is None:
            generated_at = generated_at.replace(tzinfo=timezone.utc)
        snapshot_eval = evaluate_xgb_snapshot_state(
            generated_at=generated_at,
            now=now,
            stale_threshold_hours=STALE_THRESHOLD_HOURS,
        )
        age_hours = snapshot_eval.age_hours
        quality_state = snapshot_eval.quality_state
        
        # Build response from snapshot
        report = snapshot.report_json.copy() if snapshot.report_json else {}
        
        # Add/override metadata
        report["quality_state"] = quality_state
        report["model_state"] = snapshot_eval.model_state
        report["snapshot_age_hours"] = round(age_hours, 1)
        report["generated_at"] = generated_at.isoformat()
        
        # Ensure required fields exist (backward compatibility)
        if "symbol" not in report:
            report["symbol"] = symbol
        if "data_quality" not in report:
            report["data_quality"] = {
                "news_count_7d": 0,
                "missing_days": 0,
                "coverage_pct": 0,
            }
        if "top_influencers" not in report:
            report["top_influencers"] = []
        if not report["top_influencers"]:
            recovered_importance = _load_cached_xgb_importance(session, symbol)
            if recovered_importance:
                report["top_influencers"] = recovered_importance

        # Re-label cached influencers so snapshots written before the
        # describe_feature() rollout also render human-readable names in the
        # UI. Non-destructive: pre-existing rich fields (label/description/
        # category/time_horizon) are preserved; missing ones are back-filled.
        try:
            from app.features import describe_feature

            rebuilt: list[dict] = []
            for infl in report.get("top_influencers", []) or []:
                if not isinstance(infl, dict):
                    continue
                feature_key = infl.get("feature") or infl.get("name") or ""
                if not feature_key:
                    rebuilt.append(infl)
                    continue
                meta = describe_feature(str(feature_key))
                enriched = {
                    **infl,
                    "feature": feature_key,
                    "label": infl.get("label") or meta.get("label") or feature_key,
                    "description": infl.get("description") or meta.get("description") or "",
                    "category": infl.get("category") or meta.get("category") or "technical",
                    "time_horizon": (
                        infl.get("time_horizon")
                        or meta.get("time_horizon")
                        or "intraday"
                    ),
                }
                rebuilt.append(enriched)
            report["top_influencers"] = rebuilt
        except Exception as label_err:
            logger.warning(f"Influencer re-label skipped: {label_err}")

        logger.info(f"Returning snapshot for {symbol}: age={age_hours:.1f}h, state={quality_state}")

        return report


@app.get(
    "/api/history",
    response_model=HistoryResponse,
    responses={
        404: {"model": ErrorResponse, "description": "No data found for symbol"},
    },
    summary="Get historical price and sentiment data",
    description="Returns historical data for charting, including prices and sentiment."
)
async def get_history(
    symbol: str = Query(default=TARGET_SYMBOL, description="Trading symbol"),
    days: int = Query(default=180, ge=7, le=730, description="Number of days of history")
):
    """
    Get historical price and sentiment data.
    
    IMPORTANT: sentiment_index of 0.0 is a valid value (neutral sentiment),
    not the same as missing data. We return explicit 0.0 values.
    """
    settings = get_settings()
    source = str(getattr(settings, "scoring_source", "news_articles")).strip().lower()

    with SessionLocal() as session:
        # Calculate date range
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=days)
        
        # Query prices
        raw_prices = session.query(
            PriceBar.date,
            PriceBar.close
        ).filter(
            PriceBar.symbol == symbol,
            PriceBar.date >= start_date
        ).order_by(PriceBar.date.asc()).all()
        
        from app.price_utils import finite_positive_price

        # Deduplicate same-calendar-day bars keeping the latest timestamp per day.
        deduped_prices: dict[str, float] = {}
        for row in raw_prices:
            close_val = finite_positive_price(row.close)
            if close_val is None:
                continue
            date_str = (
                row.date.strftime("%Y-%m-%d")
                if hasattr(row.date, "strftime")
                else str(row.date)[:10]
            )
            deduped_prices[date_str] = close_val

        if not deduped_prices:
            raise HTTPException(
                status_code=404,
                detail=f"No price data found for {symbol}"
            )
        
        # Query sentiment (prefer V2 when scoring source is news_processed)
        sentiments = []
        if source == "news_processed":
            sentiments = session.query(
                DailySentimentV2.date,
                DailySentimentV2.sentiment_index,
                DailySentimentV2.news_count
            ).filter(
                DailySentimentV2.date >= start_date
            ).order_by(DailySentimentV2.date.asc()).all()

            if not sentiments:
                logger.warning("No rows in daily_sentiments_v2 for history; falling back to daily_sentiments")

        if not sentiments:
            sentiments = session.query(
                DailySentiment.date,
                DailySentiment.sentiment_index,
                DailySentiment.news_count
            ).filter(
                DailySentiment.date >= start_date
            ).order_by(DailySentiment.date.asc()).all()
        
        # Create sentiment lookup (by date string for easy matching)
        sentiment_lookup = {}
        for s in sentiments:
            date_str = s.date.strftime("%Y-%m-%d") if hasattr(s.date, 'strftime') else str(s.date)[:10]
            sentiment_lookup[date_str] = {
                "sentiment_index": s.sentiment_index,
                "news_count": s.news_count
            }
        
        # Build response data
        data_points = []
        for date_str, close in deduped_prices.items():
            sent = sentiment_lookup.get(date_str)
            
            # IMPORTANT: Use explicit values, don't convert 0.0 to None
            sentiment_idx = sent["sentiment_index"] if sent is not None else None
            news_count = sent["news_count"] if sent is not None else None
            
            data_points.append(HistoryDataPoint(
                date=date_str,
                price=round(close, 4),
                sentiment_index=sentiment_idx,
                sentiment_news_count=news_count
            ))
        
        return HistoryResponse(
            symbol=symbol,
            data=data_points
        )


_HEALTH_COUNTS_CACHE: dict[str, Any] = {"ts": 0.0, "news_count": None, "price_count": None}
_HEALTH_COUNTS_TTL_S = 30.0


def _get_health_counts(session: Session) -> tuple[Optional[int], Optional[int]]:
    now = time.monotonic()
    if (
        now - _HEALTH_COUNTS_CACHE["ts"] < _HEALTH_COUNTS_TTL_S
        and _HEALTH_COUNTS_CACHE["news_count"] is not None
    ):
        return _HEALTH_COUNTS_CACHE["news_count"], _HEALTH_COUNTS_CACHE["price_count"]

    try:
        news_count = session.query(func.count(NewsArticle.id)).scalar()
        price_count = session.query(func.count(PriceBar.id)).scalar()
        _HEALTH_COUNTS_CACHE["ts"] = now
        _HEALTH_COUNTS_CACHE["news_count"] = news_count
        _HEALTH_COUNTS_CACHE["price_count"] = price_count
        return news_count, price_count
    except Exception as exc:
        logger.warning("Failed to query table counts for /api/health: %s", exc)
        return _HEALTH_COUNTS_CACHE["news_count"], _HEALTH_COUNTS_CACHE["price_count"]


@app.get(
    "/api/health",
    response_model=HealthResponse,
    summary="System health check",
    description="Returns system status including database, Redis queue, models, and pipeline lock state."
)
async def health_check():
    """
    Perform system health check.
    
    Returns status information useful for monitoring and debugging.
    Includes Redis queue status and snapshot age for Faz 1 observability.
    """
    settings = get_settings()
    model_dir = Path(settings.model_dir)
    
    # Count active models (primary TFT checkpoint + any legacy XGBoost artifacts)
    models_found = 0
    if model_dir.exists():
        tft_ckpt = model_dir / "tft" / "best_tft_asro.ckpt"
        if tft_ckpt.exists():
            models_found += 1
        models_found += len(list(model_dir.glob("xgb_*_latest.json")))
    
    # Get counts and snapshot age
    news_count = None
    price_count = None
    last_snapshot_age = None
    pipeline_locked = None

    # Freshness metadata for the System page. Each field answers a distinct
    # question — see HealthResponse for the exact definitions.
    last_pipeline_run_at: Optional[str] = None
    last_pipeline_status: Optional[str] = None
    last_snapshot_generated_at: Optional[str] = None
    last_tft_prediction_at: Optional[str] = None
    tft_model_trained_at: Optional[str] = None
    tft_reference_price_date: Optional[str] = None
    price_bar_latest_date: Optional[str] = None
    price_bar_staleness_days: Optional[int] = None

    def _iso(dt):
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()

    try:
        with SessionLocal() as session:
            news_count, price_count = _get_health_counts(session)
            pipeline_locked = is_pipeline_locked(session)

            from app.models import (
                AnalysisSnapshot,
                PipelineRunMetrics,
                TFTModelMetadata,
                TFTPredictionSnapshot,
            )

            # --- Authoritative pipeline run timestamp ------------------------
            # Read from the actual worker metrics table, not the snapshot
            # table. Snapshots are only ONE artifact of a pipeline run; a
            # failed run still records a row here.
            latest_run = (
                session.query(PipelineRunMetrics)
                .order_by(PipelineRunMetrics.run_started_at.desc())
                .first()
            )
            if latest_run is not None:
                from app.state_machines import map_pipeline_status_to_external
                ended = latest_run.run_completed_at or latest_run.run_started_at
                last_pipeline_run_at = _iso(ended)
                last_pipeline_status = map_pipeline_status_to_external(latest_run.status)

            # --- Legacy XGBoost snapshot timestamp --------------------------
            latest_snapshot = (
                session.query(AnalysisSnapshot)
                .order_by(AnalysisSnapshot.generated_at.desc())
                .first()
            )
            if latest_snapshot and latest_snapshot.generated_at:
                snap_at = latest_snapshot.generated_at
                if snap_at.tzinfo is None:
                    snap_at = snap_at.replace(tzinfo=timezone.utc)
                last_snapshot_generated_at = snap_at.isoformat()

            # --- Latest persisted TFT snapshot ------------------------------
            latest_tft = (
                session.query(TFTPredictionSnapshot)
                .filter(TFTPredictionSnapshot.symbol == TARGET_SYMBOL)
                .order_by(TFTPredictionSnapshot.generated_at.desc())
                .first()
            )
            if latest_tft is not None:
                last_tft_prediction_at = _iso(latest_tft.generated_at)
                tft_reference_price_date = latest_tft.reference_price_date
                if latest_tft.generated_at:
                    tft_at = latest_tft.generated_at
                    if tft_at.tzinfo is None:
                        tft_at = tft_at.replace(tzinfo=timezone.utc)
                    last_snapshot_age = int((datetime.now(timezone.utc) - tft_at).total_seconds())

            if last_snapshot_age is None and latest_snapshot and latest_snapshot.generated_at:
                snap_at = latest_snapshot.generated_at
                if snap_at.tzinfo is None:
                    snap_at = snap_at.replace(tzinfo=timezone.utc)
                last_snapshot_age = int((datetime.now(timezone.utc) - snap_at).total_seconds())

            if last_pipeline_run_at is None:
                last_pipeline_run_at = last_tft_prediction_at or last_snapshot_generated_at
            if last_pipeline_status is None and last_snapshot_age is not None:
                last_pipeline_status = "ok" if last_snapshot_age < 36 * 3600 else "stale"

            # --- Latest TFT training timestamp ------------------------------
            latest_tft_model = (
                session.query(TFTModelMetadata)
                .filter(
                    TFTModelMetadata.symbol == TARGET_SYMBOL,
                    TFTModelMetadata.quality_gate_passed.is_(True),
                )
                .order_by(TFTModelMetadata.trained_at.desc())
                .first()
            )
            if latest_tft_model is not None:
                tft_model_trained_at = _iso(latest_tft_model.trained_at)
                if models_found == 0:
                    models_found = 1

            # --- PriceBar freshness -----------------------------------------
            from app.price_utils import latest_finite_price_bar

            latest_bar = latest_finite_price_bar(session, TARGET_SYMBOL)
            if latest_bar is not None and latest_bar.date:
                bar_date = latest_bar.date
                if bar_date.tzinfo is None:
                    bar_date = bar_date.replace(tzinfo=timezone.utc)
                price_bar_latest_date = bar_date.strftime("%Y-%m-%d")
                price_bar_staleness_days = max(
                    int((datetime.now(timezone.utc) - bar_date).days), 0
                )

    except Exception as e:
        logger.error(f"Error getting counts: {e}")
    
    # Check Redis connectivity
    redis_ok = None
    try:
        from adapters.queue.redis import redis_healthcheck
        redis_result = await redis_healthcheck()
        redis_ok = redis_result.get("ok", False)
    except ImportError:
        # Redis adapter not available yet
        redis_ok = None
    except Exception as e:
        logger.warning(f"Redis healthcheck failed: {e}")
        redis_ok = False
    
    # Determine status
    if pipeline_locked is None:
        pipeline_locked = is_pipeline_locked()
    
    if models_found == 0:
        status = "degraded"
    elif pipeline_locked:
        status = "degraded"
    elif redis_ok is False:
        status = "degraded"
    else:
        status = "healthy"
    
    from app.accel import ACCEL_BACKEND

    return HealthResponse(
        status=status,
        db_type=get_db_type(),
        models_found=models_found,
        pipeline_locked=pipeline_locked,
        timestamp=datetime.now(timezone.utc).isoformat(),
        news_count=news_count,
        price_bars_count=price_count,
        redis_ok=redis_ok,
        last_snapshot_age_seconds=last_snapshot_age,
        last_pipeline_run_at=last_pipeline_run_at,
        last_pipeline_status=last_pipeline_status,
        last_snapshot_generated_at=last_snapshot_generated_at,
        last_tft_prediction_at=last_tft_prediction_at,
        tft_model_trained_at=tft_model_trained_at,
        tft_reference_price_date=tft_reference_price_date,
        price_bar_latest_date=price_bar_latest_date,
        price_bar_staleness_days=price_bar_staleness_days,
        accel_backend=ACCEL_BACKEND,
    )


# ---------------------------------------------------------------------------
# Market price snapshot cache.
# yfinance is fully synchronous; keep it off the event loop and reuse a
# recent payload so concurrent dashboard mounts trigger one upstream sweep.
# ---------------------------------------------------------------------------
_market_prices_cache: dict[str, Any] = {"ts": 0.0, "payload": None}
_market_prices_failure_cache: dict[str, Any] = {"ts": 0.0, "payload": None}
_MARKET_PRICES_TTL_S = 60.0
_MARKET_PRICES_FAILURE_TTL_S = 5.0
_market_prices_refresh_lock = asyncio.Lock()


def _fetch_market_prices() -> tuple[dict, bool]:
    """Fetch one market-price snapshot; the boolean is true only if complete."""
    try:
        import yfinance as yf

        settings = get_settings()
        symbols = settings.symbols_list
        tickers = yf.Tickers(' '.join(symbols))
        result = {}
        had_errors = False

        from app.heatmap import _download_history_batch, _fetch_ticker_info_safely, _history_quotes
        info_circuit_broken = False
        history_quotes: dict = {}
        # Fetch all tickers at once for efficiency.
        for symbol in symbols:
            try:
                ticker = tickers.tickers.get(symbol)
                if not ticker:
                    had_errors = True
                    result[symbol] = {"price": None, "change": None}
                    continue

                info = {}
                if not info_circuit_broken:
                    info, auth_blocked = _fetch_ticker_info_safely(ticker)
                    if auth_blocked:
                        info_circuit_broken = True
                current_price = info.get('regularMarketPrice') or info.get('currentPrice')
                change_pct = info.get('regularMarketChangePercent')
                if current_price is None:
                    if not history_quotes:
                        try:
                            history_df, _ = _download_history_batch(yf, symbols)
                            history_quotes = _history_quotes(history_df, symbols)
                        except Exception as hist_exc:
                            logger.debug("Market prices history batch fallback failed: %s", hist_exc)
                    hist_q = history_quotes.get(symbol, {})
                    current_price = hist_q.get("price")
                    if change_pct is None:
                        change_pct = hist_q.get("changePercent")

                if current_price is not None:
                    result[symbol] = {
                        "price": round(current_price, 4),
                        "change": round(change_pct, 2) if change_pct is not None else 0,
                    }
                else:
                    had_errors = True
                    result[symbol] = {"price": None, "change": None}
            except Exception as exc:
                logger.debug("Error fetching %s: %s", symbol, exc)
                had_errors = True
                result[symbol] = {"price": None, "change": None}

        return {"symbols": result}, not had_errors
    except Exception as exc:
        logger.error("Error fetching market prices: %s", exc)
        return {"error": str(exc), "symbols": {}}, False


@app.get(
    "/api/market-prices",
    summary="Get live market prices for all symbols",
    description="Returns live price and daily change for all tracked symbols (15-min delayed)."
)
async def get_market_prices():
    """
    Get live prices and daily changes for all tracked symbols.

    Uses yfinance for real-time data (15-minute delayed). yfinance is blocking,
    so the sweep runs in the threadpool behind a short TTL cache; the event
    loop never waits on it.
    """
    def _fresh_payload(cache: dict[str, Any], ttl_s: float) -> Optional[dict]:
        payload = cache["payload"]
        if payload is not None and (time.monotonic() - cache["ts"]) < ttl_s:
            return payload
        return None

    cached = _fresh_payload(_market_prices_cache, _MARKET_PRICES_TTL_S)
    if cached is not None:
        return cached
    cached_failure = _fresh_payload(_market_prices_failure_cache, _MARKET_PRICES_FAILURE_TTL_S)
    if cached_failure is not None:
        return cached_failure

    # Async waiters share the refresh without occupying additional worker threads.
    async with _market_prices_refresh_lock:
        cached = _fresh_payload(_market_prices_cache, _MARKET_PRICES_TTL_S)
        if cached is not None:
            return cached
        cached_failure = _fresh_payload(_market_prices_failure_cache, _MARKET_PRICES_FAILURE_TTL_S)
        if cached_failure is not None:
            return cached_failure

        payload, succeeded = await run_in_threadpool(_fetch_market_prices)
        refreshed_at = time.monotonic()
        if succeeded:
            _market_prices_cache["payload"] = payload
            _market_prices_cache["ts"] = refreshed_at
            _market_prices_failure_cache["payload"] = None
            _market_prices_failure_cache["ts"] = 0.0
        else:
            # Keep the last good payload intact and share this failure briefly.
            _market_prices_failure_cache["payload"] = payload
            _market_prices_failure_cache["ts"] = refreshed_at
        return payload


# =============================================================================
# Market Heatmap Endpoint
# =============================================================================


def _render_heatmap_http_response(
    *,
    request: Request,
    view: str,
    persisted: dict,
    cached_at: Optional[datetime],
    expires_at: Optional[datetime],
    refresh_error: Optional[str],
    payload_count: int,
    is_stale: bool,
    refresh_in_progress: bool,
    db_ms: float,
    request_started: float,
    memo_state: str,
) -> Response:
    """Serialize one snapshot once and attach cache/performance diagnostics."""
    from app.heatmap import flatten_heatmap_leaves, hierarchy_for_view
    from app.state_machines import resolve_heatmap_external_state

    now = datetime.now(timezone.utc)
    hierarchy_started = time.perf_counter()
    payload = hierarchy_for_view(persisted, view)
    hierarchy_ms = (time.perf_counter() - hierarchy_started) * 1000
    rendered_payload_count = len(flatten_heatmap_leaves(payload))
    cache_state = resolve_heatmap_external_state(
        payload_count=payload_count,
        is_stale=is_stale,
        refresh_in_progress=refresh_in_progress,
    ).value
    if cached_at and cached_at.tzinfo is None:
        cached_at = cached_at.replace(tzinfo=timezone.utc)
    if expires_at and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    age = max(0, int((now - cached_at).total_seconds())) if cached_at else 0
    remaining = max(0, int((expires_at - now).total_seconds())) if expires_at else 0
    payload["_meta"] = {
        "view": view,
        "is_stale": is_stale or payload_count == 0,
        "refresh_in_progress": refresh_in_progress,
        "last_updated_at": cached_at.isoformat() if cached_at else None,
        "next_refresh_at": expires_at.isoformat() if expires_at else None,
        "source_delay_minutes": 15,
        "payload_count": rendered_payload_count,
        "refresh_error": refresh_error,
        "cache_state": cache_state,
        "cache_age_seconds": age,
    }
    import hashlib
    etag_seed = f"{cached_at.isoformat() if cached_at else 'empty'}:{view}:{rendered_payload_count}:{refresh_error or ''}"
    etag = f'"{hashlib.sha256(etag_seed.encode()).hexdigest()[:24]}"'
    serialize_started = time.perf_counter()
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    serialize_ms = (time.perf_counter() - serialize_started) * 1000
    headers = {
        "ETag": etag,
        "Cache-Control": f"public, max-age={remaining if cache_state == 'fresh' else 0}, stale-while-revalidate={60 if cache_state == 'fresh' else 30}",
        "X-Heatmap-Cache": cache_state,
        "X-Heatmap-Cache-Age": str(age),
        "X-Heatmap-Memo": memo_state,
        "Server-Timing": (
            f"db;dur={db_ms:.2f}, hierarchy;dur={hierarchy_ms:.2f}, "
            f"serialize;dur={serialize_ms:.2f}, total;dur={(time.perf_counter() - request_started) * 1000:.2f}"
        ),
    }
    if request.headers.get("if-none-match") == etag and payload_count > 0:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


@app.get(
    "/api/market-heatmap",
    summary="Get CopperMind universe heatmap (15-min cache)",
    description="Returns a backward-compatible theme tree or a dynamic market hierarchy.",
)
async def get_market_heatmap(
    background_tasks: BackgroundTasks,
    request: Request,
    view: str = Query(default="themes", pattern="^(themes|market)$"),
):
    from app.models import HeatmapCache
    from app.heatmap import (
        flatten_heatmap_leaves,
        get_heatmap_snapshot_memo,
        refresh_market_heatmap,
        store_heatmap_snapshot_memo,
    )

    request_started = time.perf_counter()
    now = datetime.now(timezone.utc)
    memo = get_heatmap_snapshot_memo(now)
    if memo is not None:
        memo_payload = memo["payload"]
        return _render_heatmap_http_response(
            request=request,
            view=view,
            persisted=memo_payload,
            cached_at=memo["cached_at"],
            expires_at=memo["expires_at"],
            refresh_error=memo["refresh_error"],
            payload_count=len(flatten_heatmap_leaves(memo_payload)),
            is_stale=False,
            refresh_in_progress=False,
            db_ms=0.0,
            request_started=request_started,
            memo_state="hit",
        )
    with SessionLocal() as session:
        db_started = time.perf_counter()
        cache = session.query(HeatmapCache).first()
        if cache is None:
            cache = HeatmapCache(payload_json={}, cached_at=now, expires_at=now)
            session.add(cache)
            session.flush()

        from app.state_machines import evaluate_heatmap_cache_state

        persisted = cache.payload_json if isinstance(cache.payload_json, dict) else {}
        persisted_leaves = flatten_heatmap_leaves(persisted)
        payload_count = len(persisted_leaves)
        needs_enrichment = any(not leaf.get("instrumentType") for leaf in persisted_leaves)
        decision = evaluate_heatmap_cache_state(
            payload_count=payload_count,
            needs_enrichment=needs_enrichment,
            expires_at=cache.expires_at,
            refresh_started_at=cache.refresh_started_at,
            refresh_error=cache.refresh_error,
            now=now,
        )
        if decision.stuck_lock_expired:
            logger.warning("Heatmap refresh appears stuck; clearing in-flight marker")
            cache.refresh_started_at = None

        expires_at = cache.expires_at
        if expires_at and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        is_stale = decision.is_stale
        refresh_in_progress = decision.refresh_in_progress
        if decision.should_trigger_refresh:
            # Persist before enqueueing so concurrent empty-cache requests do
            # not each schedule a provider refresh.
            cache.refresh_started_at = now
            session.commit()
            background_tasks.add_task(refresh_market_heatmap)
        elif session.dirty or session.new:
            session.commit()
        db_ms = (time.perf_counter() - db_started) * 1000
        cached_at = cache.cached_at
        if cached_at and cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=timezone.utc)
        if not is_stale and not refresh_in_progress and cached_at and expires_at:
            store_heatmap_snapshot_memo(persisted, cached_at, expires_at, cache.refresh_error)
        return _render_heatmap_http_response(
            request=request,
            view=view,
            persisted=persisted,
            cached_at=cached_at,
            expires_at=expires_at,
            refresh_error=cache.refresh_error,
            payload_count=payload_count,
            is_stale=is_stale,
            refresh_in_progress=refresh_in_progress,
            db_ms=db_ms,
            request_started=request_started,
            memo_state="miss",
        )


@app.get("/api/market-heatmap/context", summary="Get cached news context for a heatmap category")
async def get_market_heatmap_context(
    response: Response,
    category_id: str = Query(min_length=4, max_length=64),
    view: str = Query(default="market", pattern="^(themes|market)$"),
):
    """Match seven-day cached news to a valid category without LLM work."""
    from app.heatmap import find_category, flatten_heatmap_leaves, hierarchy_for_view, news_match_scores
    from app.models import HeatmapCache

    with SessionLocal() as session:
        cache = session.query(HeatmapCache).first()
        if not cache or not isinstance(cache.payload_json, dict):
            raise HTTPException(status_code=404, detail="Heatmap snapshot is unavailable")
        category = find_category(hierarchy_for_view(cache.payload_json, view), category_id)
        if category is None:
            raise HTTPException(status_code=404, detail="Unknown heatmap category")
        leaves = flatten_heatmap_leaves(category)
        rows = (
            _news_projection_query(session)
            .filter(NewsRaw.published_at >= datetime.now(timezone.utc) - timedelta(days=7))
            .order_by(desc(NewsRaw.published_at))
            .limit(250)
            .all()
        )
        best = None
        best_score = 0
        stock_best: dict[str, tuple[int, object, object, object]] = {}
        for row in rows:
            raw, processed, sentiment = _unpack_news_projection_row(row)
            title = str(raw.title or "")
            description = str(raw.description or "")
            scores = news_match_scores(title, description, leaves)
            score = sum(scores.values())
            if score > best_score:
                best_score = score
                best = (raw, processed, sentiment)

            for symbol, stock_score in scores.items():
                previous = stock_best.get(symbol)
                if stock_score > 0 and (previous is None or stock_score > previous[0]):
                    stock_best[symbol] = (stock_score, raw, processed, sentiment)

        def serialize_news(match):
            if match is None:
                return None
            raw, processed, sentiment = match
            summary = str(raw.description or "").strip()[:360]
            if not summary and sentiment is not None:
                summary = _extract_reasoning_text(sentiment.reasoning_json) or ""
            return {
                "id": int(processed.id), "title": str(raw.title or ""),
                "summary": summary or None, "url": str(raw.url or "") or None,
                "publisher": getattr(raw, "publisher", None) or _extract_publisher(raw.raw_payload),
                "publishedAt": raw.published_at.isoformat() if raw.published_at else None,
                "sentiment": getattr(sentiment, "label", None) if sentiment else None,
                "translations": parse_news_translations(getattr(processed, "translations_json", None)),
            }
        news = serialize_news(best)
        stock_news = {
            symbol: serialize_news((raw, processed, sentiment))
            for symbol, (_score, raw, processed, sentiment) in stock_best.items()
        }
        response.headers["Cache-Control"] = "private, max-age=300"
        return {
            "categoryId": category_id,
            "categoryName": category.get("name"),
            "symbolCount": len(leaves),
            "news": news,
            "stockNews": stock_news,
        }



# =============================================================================
# Live Price Endpoint (Twelve Data - Real-time)
# =============================================================================

@app.get(
    "/api/live-price",
    summary="Get canonical copper futures price",
    description=(
        "Returns the canonical CopperMind target price. The project standard is "
        "COMEX copper futures via HG=F; no spot XCU/USD substitution is applied."
    )
)
async def get_live_price(
    symbol: str = Query(default=TARGET_SYMBOL, description="Canonical CopperMind symbol")
):
    """
    Get the current canonical target price.

    The helper enforces exact-instrument lookup: HG=F uses yfinance first and
    falls back to the latest DB close. Spot XCU/USD is no longer used by the UI.
    """
    def _load_price() -> Optional[float]:
        # yfinance is blocking; keep it off the event loop.
        from app.inference import get_current_price

        with SessionLocal() as session:
            return get_current_price(session, symbol)

    try:
        price = await run_in_threadpool(_load_price)
        return {
            "symbol": symbol,
            "price": round(float(price), 4) if price is not None else None,
            "error": None if price is not None else "No price data",
        }
    except Exception as e:
        logger.error("Canonical live price error: %s", e)
        return {"price": None, "error": "API error"}


# =============================================================================
# WebSocket Live Price Streaming (Yahoo Finance)
# =============================================================================

@app.websocket("/ws/live-price")
async def websocket_live_price(
    websocket: WebSocket,
    symbol: str = Query(default=TARGET_SYMBOL, description="Canonical CopperMind symbol"),
):
    """
    WebSocket endpoint for real-time copper price streaming.

    Streams the canonical CopperMind instrument from Yahoo Finance's websocket.
    TradingView uses COMEX:HG1! for the same futures contract, but Yahoo uses
    HG=F; provider-specific mapping is handled before subscribing.
    """
    import asyncio
    import json
    import websockets
    import yfinance as yf

    from app.state_machines import LivePriceWsPhase, LivePriceWsStateMachine

    await websocket.accept()
    ws_machine = LivePriceWsStateMachine()
    canonical_symbol = canonicalize_instrument_symbol(symbol)
    yahoo_symbol = resolve_provider_symbol(canonical_symbol, "yahoo_websocket")
    yahoo_ws_url = "wss://streamer.finance.yahoo.com/?version=2"

    def _as_float(value):
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _as_int(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    async def send_payload(payload: dict):
        await websocket.send_json(
            {
                "symbol": canonical_symbol,
                "provider_symbol": yahoo_symbol,
                "provider": "yahoo_finance",
                **payload,
            }
        )

    async def send_initial_snapshot():
        from app.inference import get_current_price

        def read_price():
            with SessionLocal() as session:
                return get_current_price(session, canonical_symbol)

        price = await asyncio.to_thread(read_price)
        if price is not None:
            ws_machine.transition(LivePriceWsPhase.INITIAL_SNAPSHOT)
            await send_payload(
                {
                    "price": round(float(price), 4),
                    "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                    "received_at": datetime.now(timezone.utc).isoformat(),
                    "source": "yfinance_snapshot",
                    "error": None,
                }
            )

    async def watch_client_disconnect():
        while True:
            await websocket.receive_text()

    async def stream_yahoo_prices():
        decoder = yf.AsyncWebSocket(verbose=False)

        while True:
            try:
                async with websockets.connect(
                    yahoo_ws_url,
                    ping_interval=15,
                    ping_timeout=10,
                    close_timeout=5,
                ) as yahoo_ws:
                    await yahoo_ws.send(json.dumps({"subscribe": [yahoo_symbol]}))
                    ws_machine.transition(LivePriceWsPhase.SUBSCRIBED)
                    await send_payload(
                        {
                            "status": LivePriceWsPhase.SUBSCRIBED.value,
                            "source": "yahoo_finance_websocket",
                            "error": None,
                        }
                    )

                    async for message in yahoo_ws:
                        raw = json.loads(message)
                        encoded = raw.get("message")
                        if not encoded:
                            continue

                        decoded = decoder._decode_message(encoded)
                        if decoded.get("id") not in {None, yahoo_symbol}:
                            continue

                        price = _as_float(decoded.get("price"))
                        if price is None:
                            continue

                        ws_machine.transition(LivePriceWsPhase.STREAMING)
                        await send_payload(
                            {
                                "price": price,
                                "timestamp": _as_int(decoded.get("time")),
                                "received_at": datetime.now(timezone.utc).isoformat(),
                                "source": "yahoo_finance_websocket",
                                "change": _as_float(decoded.get("change")),
                                "change_percent": _as_float(decoded.get("change_percent")),
                                "day_volume": _as_float(decoded.get("day_volume")),
                                "day_high": _as_float(decoded.get("day_high")),
                                "day_low": _as_float(decoded.get("day_low")),
                                "market_hours": decoded.get("market_hours"),
                                "error": None,
                            }
                        )

            except asyncio.CancelledError:
                raise
            except WebSocketDisconnect:
                raise
            except Exception as e:
                ws_machine.transition(LivePriceWsPhase.RECONNECTING)
                logger.warning("Yahoo websocket stream interrupted for %s: %s", yahoo_symbol, e)
                try:
                    await send_payload(
                        {
                            "status": LivePriceWsPhase.RECONNECTING.value,
                            "source": "yahoo_finance_websocket",
                            "error": "stream reconnecting",
                        }
                    )
                except Exception:
                    raise WebSocketDisconnect()
                await asyncio.sleep(5)

    disconnect_task = None
    stream_task = None

    try:
        await send_initial_snapshot()
        disconnect_task = asyncio.create_task(watch_client_disconnect())
        stream_task = asyncio.create_task(stream_yahoo_prices())

        done, pending = await asyncio.wait(
            {disconnect_task, stream_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
        for task in done:
            task.result()
    except WebSocketDisconnect:
        logger.info("Client disconnected from live-price WebSocket")
    except Exception as e:
        logger.error("Yahoo live-price WebSocket error: %s", e)
        try:
            await websocket.send_json({"error": "Connection error"})
        except Exception:
            pass
    finally:
        for task in (disconnect_task, stream_task):
            if task is not None and not task.done():
                task.cancel()


# =============================================================================
# AI Commentary Endpoint
# =============================================================================

@app.get(
    "/api/commentary",
    summary="AI-generated market commentary",
    description="Returns the AI-generated analysis stored after pipeline completion."
)
async def get_commentary(
    symbol: str = Query(default=TARGET_SYMBOL, description="Symbol to get commentary for")
):
    """
    Get AI commentary for the specified symbol.
    
    Commentary is generated once after each pipeline run and stored in the database.
    This endpoint simply returns the stored commentary without making new API calls.
    """
    from app.commentary import get_commentary_from_db
    from app.companion import build_companion_state, extract_commentary_sections
    from app.models import TFTPredictionSnapshot

    explain_payload: Optional[dict] = None
    tft_payload: Optional[dict] = None

    with SessionLocal() as session:
        result = get_commentary_from_db(session, symbol)

        # Snapshot-first companion enrichment: NEVER run live TFT inference.
        # The latest persisted snapshot contributes stance/energy/xai context
        # only while it stays fresh (`_tft_snapshot_invalid_reasons`); when
        # missing, stale, or unreadable, everything degrades to None and the
        # endpoint must not fail.
        try:
            snapshot = (
                session.query(TFTPredictionSnapshot)
                .filter(TFTPredictionSnapshot.symbol == symbol)
                .order_by(TFTPredictionSnapshot.generated_at.desc())
                .first()
            )
            if snapshot is not None and not _tft_snapshot_invalid_reasons(
                session, symbol, snapshot
            ):
                if isinstance(snapshot.explain_json, dict):
                    explain_payload = snapshot.explain_json
                if isinstance(snapshot.payload_json, dict):
                    tft_payload = snapshot.payload_json
        except Exception as exc:
            logger.warning(
                "TFT snapshot enrichment failed for %s; companion degrades without XAI: %s",
                symbol,
                exc,
            )

    sections = extract_commentary_sections(
        result["commentary"] if result else None, explain_payload
    )
    companion_state = build_companion_state(
        symbol=symbol,
        commentary_record=result,
        explain_payload=explain_payload,
        tft_payload=tft_payload,
    )

    if result:
        return {
            "symbol": symbol,
            "commentary": result["commentary"],
            "error": None,
            "generated_at": result["generated_at"],
            "ai_stance": result.get("ai_stance", "NEUTRAL"),
            "generation_mode": result.get("generation_mode", "unknown"),
            "model_name": result.get("model_name"),
            "fallback_reason": result.get("fallback_reason"),
            "sections": sections,
            "companion_state": companion_state,
            "translations": result.get("translations") or {},
        }
    else:
        return {
            "symbol": symbol,
            "commentary": None,
            "error": "No commentary available. Commentary is generated after pipeline runs.",
            "generated_at": None,
            "ai_stance": "NEUTRAL",
            "generation_mode": "unavailable",
            "model_name": None,
            "fallback_reason": "not_generated",
            "sections": sections,
            "companion_state": companion_state,
            "translations": {},
        }


# =============================================================================
# Root redirect (optional convenience)
# =============================================================================

_tft_cache: dict = {}
_TFT_CACHE_TTL_S = 300  # 5 minutes



def _latest_price_bar_date(session, symbol: str) -> Optional[date]:
    """Return the latest valid weekday market bar date for a forecast symbol."""
    import math

    query = (
        session.query(PriceBar)
        .filter(PriceBar.symbol == symbol)
        .order_by(PriceBar.date.desc())
    )
    if hasattr(query, "limit"):
        query = query.limit(30)
    rows = query.all() if hasattr(query, "all") else [query.first()]
    for bar in rows:
        if bar is None or bar.date is None or bar.close is None:
            continue
        try:
            close_val = float(bar.close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_val) or close_val <= 0.0:
            continue
        value = bar.date
        bar_date = value.date() if isinstance(value, datetime) else value
        if isinstance(bar_date, date) and bar_date.weekday() < 5:
            return bar_date
    return None


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Treat naive persisted timestamps as UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_ref_date(value: Optional[str]) -> Optional[date]:
    """Parse a `YYYY-MM-DD` snapshot reference date, tolerating malformed values."""
    if not value:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _tft_snapshot_invalid_reasons(
    session,
    symbol: str,
    snapshot,
    latest_price_date: Optional[date] = None,
) -> list[str]:
    """
    Freshness reasons that make a TFT snapshot unsafe to serve.

    Mirrors the snapshot-first contract of `/api/analysis/tft/{symbol}`: an
    empty list means no currently-promoted (quality-gate-passed) model is
    newer than the snapshot, and the snapshot is anchored to the latest
    PriceBar. Note this does not verify that a gate-passed model row exists at
    all — when the metadata table has no such row the test is vacuous by
    design (there is nothing newer to compare against).
    """
    from app.models import TFTModelMetadata
    from app.state_machines import evaluate_tft_snapshot_freshness

    gen_at = _as_utc(snapshot.generated_at)

    # Only a quality-gate-passed model should invalidate the snapshot. A
    # failed model being newer must NOT force live inference, since that
    # would serve a rejected checkpoint.
    model_meta = (
        session.query(TFTModelMetadata)
        .filter(
            TFTModelMetadata.symbol == symbol,
            TFTModelMetadata.quality_gate_passed.is_(True),
        )
        .order_by(TFTModelMetadata.trained_at.desc())
        .first()
    )
    trained_at = _as_utc(model_meta.trained_at) if model_meta else None

    payload = snapshot.payload_json if isinstance(snapshot.payload_json, dict) else {}
    prediction = (
        payload.get("prediction")
        if isinstance(payload.get("prediction"), dict)
        else {}
    )
    reference_price_date = (
        snapshot.reference_price_date
        or prediction.get("reference_price_date")
    )
    ref_date = _parse_ref_date(reference_price_date)
    if latest_price_date is None:
        latest_price_date = _latest_price_bar_date(session, symbol)

    return evaluate_tft_snapshot_freshness(
        snapshot_generated_at=gen_at,
        promoted_model_trained_at=trained_at,
        reference_price_date_raw=reference_price_date,
        parsed_ref_date=ref_date,
        latest_price_date=latest_price_date,
        today_utc=datetime.now(timezone.utc).date(),
    )


@app.get(
    "/api/analysis/tft/{symbol}",
    summary="Get TFT-ASRO deep learning analysis",
    description=(
        "Returns probabilistic multi-quantile prediction from the Temporal "
        "Fusion Transformer model. Serves the latest TFT snapshot produced by "
        "the daily pipeline worker. Snapshot-only: never runs inline live inference."
    ),
    responses={
        200: {"description": "TFT-ASRO analysis with quantile predictions"},
        400: {"description": "Live inference request rejected"},
        404: {"description": "TFT snapshot not available"},
    },
)
async def get_tft_analysis(
    symbol: str = TARGET_SYMBOL,
    source: str = "snapshot",
):
    """
    Get TFT-ASRO analysis for the given symbol.

    `source` semantics:
      * `snapshot` (default) — serve the latest persisted TFTPredictionSnapshot.
      * `live`                — rejected with 400 (heavy PyTorch inference belongs
        in background pipeline workers, not inline HTTP request handlers).
    """
    source = (source or "snapshot").strip().lower()
    if source == "live":
        raise HTTPException(
            status_code=400,
            detail="Live TFT inference on HTTP handlers is prohibited by architecture contract. Use the pipeline worker.",
        )
    if source != "snapshot":
        raise HTTPException(
            status_code=400,
            detail="source must be one of: snapshot, live",
        )

    from app.models import TFTPredictionSnapshot

    with SessionLocal() as session:
        latest = (
            session.query(TFTPredictionSnapshot)
            .filter(TFTPredictionSnapshot.symbol == symbol)
            .order_by(TFTPredictionSnapshot.generated_at.desc())
            .first()
        )
        if latest is None or not isinstance(latest.payload_json, dict):
            raise HTTPException(
                status_code=404,
                detail=f"No TFT prediction snapshot found for {symbol}. Run the pipeline worker to generate a forecast.",
            )

        payload = dict(latest.payload_json)
        gen_at = _as_utc(latest.generated_at)
        prediction = (
            payload.get("prediction")
            if isinstance(payload.get("prediction"), dict)
            else {}
        )
        is_healthy = bool(
            payload.get("is_forecast_healthy", True) is not False
            and payload.get("model_state") != "retrain_required"
            and payload.get("quality_state") != "degraded"
        )
        invalid_reasons = _tft_snapshot_invalid_reasons(session, symbol, latest)
        if is_healthy:
            payload.setdefault("primary_horizon", "5D")
            payload.setdefault("primary_forecast_return", prediction.get("weekly_return"))
            payload.setdefault("primary_forecast_q10", prediction.get("weekly_return_q10_calibrated"))
            payload.setdefault("primary_forecast_q90", prediction.get("weekly_return_q90_calibrated"))
            payload.setdefault("t1_return", prediction.get("predicted_return_median"))
        else:
            payload["is_forecast_healthy"] = False
            payload.setdefault("primary_horizon", None)
        payload.setdefault("t1_impulse", payload.get("t1_impulse"))
        payload.setdefault("return_space", prediction.get("return_space"))
        if invalid_reasons:
            payload["is_stale"] = True
            payload["snapshot_invalid_reasons"] = invalid_reasons
        else:
            payload.setdefault("is_stale", False)
        payload["source"] = "snapshot"
        payload["snapshot_generated_at"] = (
            gen_at.isoformat() if gen_at else None
        )
        return payload


@app.get(
    "/api/explain/{symbol}",
    response_model=Dict[str, Any],
    summary="Get stored TFT-ASRO model-focus explanation",
    description=(
        "Returns the per-forecast model focus (variable-selection weights and "
        "temporal attention) stored with the latest TFT snapshot produced by "
        "the pipeline worker. Snapshot-only: unlike /api/analysis/tft, it "
        "never runs live inference. A missing or stale snapshot returns 404 "
        "with a reason so the UI can render an explicit empty state."
    ),
    responses={
        200: {"description": "Stored per-forecast explanation payload"},
        404: {"description": "No fresh TFT snapshot explanation is available"},
    },
)
def get_tft_explain(symbol: str = TARGET_SYMBOL):
    """
    Get the stored TFT-ASRO explanation for the given symbol.

    Explanations are computed once by the pipeline worker and persisted with
    the snapshot (`explain_json`). This endpoint is snapshot-only like the
    documented contract: a missing, stale, or explanation-less snapshot is
    404. Declared as a sync `def` handler so the framework runs it in the
    threadpool — the freshness check touches three tables and must not block
    the event loop.
    """
    from app.models import TFTPredictionSnapshot

    try:
        with SessionLocal() as session:
            latest = (
                session.query(TFTPredictionSnapshot)
                .filter(TFTPredictionSnapshot.symbol == symbol)
                .order_by(TFTPredictionSnapshot.generated_at.desc())
                .first()
            )
            if latest is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"No TFT snapshot for {symbol}. Explanation will be "
                        "available after the next pipeline refresh."
                    ),
                )

            invalid_reasons = _tft_snapshot_invalid_reasons(session, symbol, latest)
            if invalid_reasons:
                raise HTTPException(
                    status_code=404,
                    detail=f"TFT snapshot is stale: {'; '.join(invalid_reasons)}",
                )

            explain_payload = latest.explain_json
            if not isinstance(explain_payload, dict):
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Explanation not available for this snapshot. Try again "
                        "after the next pipeline refresh."
                    ),
                )

            # Re-enrich stored variable-selection entries with current describe_feature()
            # labels, categories, and plain-English descriptions on read so cached
            # snapshots immediately reflect improved feature explanations.
            try:
                from app.features import describe_feature

                vs = explain_payload.get("variable_selection")
                if isinstance(vs, dict):
                    enriched_vs = dict(vs)
                    for bucket in ("encoder", "decoder", "static"):
                        entries = vs.get(bucket)
                        if not isinstance(entries, list):
                            continue
                        enriched_entries = []
                        for item in entries:
                            if not isinstance(item, dict) or not item.get("feature") or "label" not in item:
                                enriched_entries.append(item)
                                continue
                            meta = describe_feature(str(item["feature"]))
                            enriched_entries.append(
                                {
                                    **item,
                                    "label": meta.get("label") or item.get("label") or item["feature"],
                                    "description": meta.get("description") or item.get("description") or "",
                                    "category": meta.get("category") or item.get("category") or "Other",
                                    "time_horizon": meta.get("time_horizon") or item.get("time_horizon") or "",
                                }
                            )
                        enriched_vs[bucket] = enriched_entries
                    explain_payload = {**explain_payload, "variable_selection": enriched_vs}
            except Exception as enrich_err:
                logger.warning("Explain payload re-enrichment skipped: %s", enrich_err)

            return explain_payload
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("TFT explain lookup failed for %s: %s", symbol, exc, exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="Explanation lookup failed; retry shortly.",
        )


@app.get("/", include_in_schema=False)
async def root_redirect():
    """Redirect root to API docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/api/docs")


@app.get("/api", include_in_schema=False)
async def api_root():
    """API root information."""
    return {
        "name": "CopperMind API",
        "version": "1.0.0",
        "docs": "/api/docs",
        "health": "/api/health"
    }


# =============================================================================
# Pipeline Management Endpoints
# =============================================================================


_PIPELINE_AUTH_FAILURES: dict[str, list[datetime]] = defaultdict(list)


def _pipeline_auth_key(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _record_pipeline_auth_failure(key: str) -> None:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=10)
    recent = [ts for ts in _PIPELINE_AUTH_FAILURES[key] if ts >= cutoff]
    recent.append(now)
    _PIPELINE_AUTH_FAILURES[key] = recent
    if len(recent) > 5:
        raise HTTPException(
            status_code=429,
            detail="Too many invalid pipeline trigger attempts",
        )


def verify_pipeline_secret(
    request: Request,
    authorization: Optional[str] = Header(None),
) -> None:
    """
    Verify the pipeline trigger secret from Authorization header.
    
    Expected format: Authorization: Bearer <PIPELINE_TRIGGER_SECRET>
    """
    settings = get_settings()
    
    auth_key = _pipeline_auth_key(request)

    # If no secret is configured, reject all requests (fail secure)
    if not settings.pipeline_trigger_secret:
        logger.warning("Pipeline trigger attempted but PIPELINE_TRIGGER_SECRET not configured")
        _record_pipeline_auth_failure(auth_key)
        raise HTTPException(
            status_code=401,
            detail="Pipeline trigger authentication not configured. Set PIPELINE_TRIGGER_SECRET."
        )
    
    # Check Authorization header
    if not authorization:
        _record_pipeline_auth_failure(auth_key)
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header. Expected: Bearer <token>"
        )
    
    # Parse Bearer token
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        _record_pipeline_auth_failure(auth_key)
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization format. Expected: Bearer <token>"
        )
    
    token = parts[1]
    
    # Constant-time comparison to prevent timing attacks
    import secrets
    if not secrets.compare_digest(token, settings.pipeline_trigger_secret):
        logger.warning("Pipeline trigger attempted with invalid token")
        _record_pipeline_auth_failure(auth_key)
        raise HTTPException(
            status_code=401,
            detail="Invalid pipeline trigger token"
        )

    _PIPELINE_AUTH_FAILURES.pop(auth_key, None)
    # This dependency also protects the status-polling GET endpoint. Keep
    # successful auth at debug level so a 30-second poll does not look like a
    # repeated trigger in production logs.
    logger.debug("Pipeline endpoint request authorized successfully")


@app.post(
    "/api/pipeline/trigger",
    summary="Enqueue pipeline job (requires authentication)",
    description="Enqueue a pipeline job to Redis queue. Worker executes the job. Requires Authorization: Bearer <PIPELINE_TRIGGER_SECRET> header.",
    responses={
        200: {"description": "Pipeline job enqueued successfully"},
        401: {"description": "Unauthorized - missing or invalid token"},
        409: {"description": "Pipeline already running"},
        503: {"description": "Redis queue unavailable"},
    },
)
async def trigger_pipeline(
    train_model: bool = Query(default=False, description="Train/retrain XGBoost model"),
    trigger_source: str = Query(
        default="api",
        max_length=32,
        pattern="^(api|cron|manual|github-actions)$",
        description="Source of trigger (api, cron, manual, github-actions)",
    ),
    _auth: None = Depends(verify_pipeline_secret),
):
    """
    Enqueue a pipeline job to Redis queue.
    
    This endpoint does NOT run the pipeline - it only enqueues a job.
    The worker service consumes and executes the job.
    
    Returns:
        run_id: UUID for tracking this pipeline run
        enqueued: True if job was enqueued successfully
    """
    # Check if pipeline is already running (advisory lock check)
    # Note: This is a weak check - the worker will do the authoritative lock check
    if is_pipeline_locked():
        raise HTTPException(
            status_code=409,
            detail="Pipeline is already running. Please wait for it to complete."
        )
    
    try:
        from adapters.queue.jobs import enqueue_pipeline_job
        from app.state_machines import (
            PipelineRunEvent,
            PipelineRunStatus,
            transition_pipeline_run,
        )
        import uuid

        now = datetime.now(timezone.utc)
        run_id = str(uuid.uuid4())
        orphan_cutoff = now - timedelta(minutes=get_settings().pipeline_orphan_timeout_minutes)
        with SessionLocal() as session:
            orphans = session.query(PipelineRunMetrics).filter(
                PipelineRunMetrics.status.in_((
                    PipelineRunStatus.QUEUED.value,
                    PipelineRunStatus.RUNNING.value,
                )),
                PipelineRunMetrics.run_started_at < orphan_cutoff,
            ).all()
            for orphan in orphans:
                transition_pipeline_run(
                    orphan,
                    PipelineRunEvent.EXPIRE_ORPHAN,
                    now=now,
                    error_message="worker_interrupted",
                )
            queued_metrics = PipelineRunMetrics(
                run_id=run_id,
                run_started_at=now,
                enqueued_at=now,
                trigger_source=trigger_source,
                train_model_requested=train_model,
            )
            transition_pipeline_run(
                queued_metrics,
                PipelineRunEvent.ENQUEUE,
                now=now,
            )
            session.add(queued_metrics)
            session.commit()

        result = await enqueue_pipeline_job(
            train_model=train_model,
            trigger_source=trigger_source,
            run_id=run_id,
        )
        with SessionLocal() as session:
            queued = session.query(PipelineRunMetrics).filter(PipelineRunMetrics.run_id == run_id).first()
            if queued is not None:
                queued.job_id = result["job_id"]
                session.commit()
        
        logger.info(f"Pipeline job enqueued: run_id={result['run_id']}, trigger={trigger_source}")
        
        return {
            "status": "enqueued",
            "message": "Pipeline job enqueued. Worker will execute. Check /api/health for status.",
            "run_id": result["run_id"],
            "job_id": result["job_id"],
            "train_model": train_model,
            "trigger_source": trigger_source,
        }
        
    except Exception as e:
        logger.error(f"Failed to enqueue pipeline job: {e}")
        if "run_id" in locals():
            from app.state_machines import PipelineRunEvent, transition_pipeline_run
            with SessionLocal() as session:
                queued = session.query(PipelineRunMetrics).filter(PipelineRunMetrics.run_id == run_id).first()
                if queued is not None:
                    transition_pipeline_run(
                        queued,
                        PipelineRunEvent.ENQUEUE_FAILED,
                        now=datetime.now(timezone.utc),
                        error_message=f"enqueue_failed: {str(e)[:800]}",
                    )
                    session.commit()
        raise HTTPException(
            status_code=503,
            detail=f"Failed to enqueue job. Redis may be unavailable: {str(e)}"
        )


@app.get(
    "/api/pipeline/runs/{run_id}",
    summary="Get terminal-aware pipeline run status (requires authentication)",
)
async def get_pipeline_run_status(
    run_id: str,
    _auth: None = Depends(verify_pipeline_secret),
):
    from app.state_machines import (
        PipelineRunEvent,
        PipelineRunStatus,
        transition_pipeline_run,
    )

    with SessionLocal() as session:
        record = session.query(PipelineRunMetrics).filter(PipelineRunMetrics.run_id == run_id).first()
        if record is None:
            raise HTTPException(status_code=404, detail="Pipeline run not found")

        # A worker process can be killed by arq's job_timeout after its metrics
        # row has been set to "running". Its finally block releases the
        # PostgreSQL advisory lock, but a hard cancellation/process death may
        # prevent the row from being finalized. Recover that row on polling so
        # clients do not receive "running" forever. Keep a short grace period
        # for the worker's startup/lock-acquisition window and only fail it
        # when PostgreSQL confirms that no worker owns the global lock.
        if (
            record.status == PipelineRunStatus.RUNNING.value
            and record.worker_started_at is not None
            and get_db_type() == "postgresql"
        ):
            worker_started_at = record.worker_started_at
            if worker_started_at.tzinfo is None:
                worker_started_at = worker_started_at.replace(tzinfo=timezone.utc)
            run_age = datetime.now(timezone.utc) - worker_started_at
            if run_age > timedelta(minutes=2):
                try:
                    from adapters.db.lock import is_lock_held, PIPELINE_LOCK_KEY

                    lock_held = is_lock_held(session, PIPELINE_LOCK_KEY)
                except Exception:
                    # An inconclusive lock query must never mark a live run as
                    # failed; a later poll can retry the recovery check.
                    logger.exception(
                        "Could not verify worker lock for pipeline run %s",
                        run_id,
                    )
                    lock_held = True

                if not lock_held:
                    completed_at = datetime.now(timezone.utc)
                    transition_pipeline_run(
                        record,
                        PipelineRunEvent.LOST_LOCK,
                        now=completed_at,
                        error_message="worker_lost_lock_before_finalizing",
                    )
                    record.duration_seconds = run_age.total_seconds()
                    session.commit()
                    logger.error(
                        "Recovered stale pipeline run %s: worker lock is no longer held",
                        run_id,
                    )

        try:
            stages = json.loads(record.stage_results_json or "{}")
        except (TypeError, ValueError):
            stages = {}
        return {
            "run_id": record.run_id,
            "status": record.status,
            "quality_state": record.quality_state,
            "enqueued_at": record.enqueued_at.isoformat() if record.enqueued_at else None,
            "worker_started_at": record.worker_started_at.isoformat() if record.worker_started_at else None,
            "completed_at": record.run_completed_at.isoformat() if record.run_completed_at else None,
            "error_message": record.error_message,
            "stage_results": stages,
            "fallback_counts": {
                "llm_success": record.llm_success_count or 0,
                "operational": record.operational_fallback_count or 0,
                "policy": record.policy_fallback_count or 0,
            },
            "commentary_generation_mode": record.commentary_generation_mode,
            "artifact_version": record.artifact_version,
            "promoted_artifact_version": record.promoted_artifact_version,
            "train_model_requested": bool(record.train_model_requested),
        }


# =============================================================================
# New User-Facing Endpoints
# =============================================================================

@app.get(
    "/api/analysis/consensus",
    response_model=ConsensusSignal,
    summary="Get consensus signal",
    description=(
        "Combines the latest XGBoost 1D diagnostic snapshot and fresh, healthy "
        "TFT-ASRO primary 5D weekly snapshot into a directional consensus."
    ),
)
async def get_consensus(
    symbol: str = Query(default=TARGET_SYMBOL, description="Trading symbol")
):
    import math
    from app.models import TFTPredictionSnapshot
    from deep_learning.inference.predictor import ensemble_directional_vote

    tft_return = 0.0
    tft_degraded = False
    degraded_reasons: list[str] = []

    try:
        with SessionLocal() as session:
            latest = (
                session.query(TFTPredictionSnapshot)
                .filter(TFTPredictionSnapshot.symbol == symbol)
                .order_by(TFTPredictionSnapshot.generated_at.desc())
                .first()
            )
            if latest is None or not isinstance(latest.payload_json, dict):
                tft_degraded = True
                degraded_reasons = ["missing_tft_snapshot"]
            else:
                invalid_reasons = _tft_snapshot_invalid_reasons(session, symbol, latest)
                tft_payload = latest.payload_json
                prediction = (
                    tft_payload.get("prediction")
                    if isinstance(tft_payload.get("prediction"), dict)
                    else None
                )
                is_healthy = bool(
                    tft_payload.get("is_forecast_healthy", True) is not False
                    and tft_payload.get("model_state") != "retrain_required"
                    and tft_payload.get("quality_state") != "degraded"
                    and "error" not in tft_payload
                    and prediction is not None
                )
                if invalid_reasons or not is_healthy:
                    tft_degraded = True
                    degraded_reasons = list(invalid_reasons) or ["tft_snapshot_degraded"]
                else:
                    wf = (
                        tft_payload.get("weekly_forecast")
                        if isinstance(tft_payload.get("weekly_forecast"), dict)
                        else {}
                    )
                    raw_tft = tft_payload.get("primary_forecast_return")
                    if raw_tft is None:
                        raw_tft = wf.get("expected_return")
                    if raw_tft is None and prediction is not None:
                        raw_tft = prediction.get("weekly_return")
                    try:
                        parsed_tft = float(raw_tft) if raw_tft is not None else float("nan")
                    except (TypeError, ValueError):
                        parsed_tft = float("nan")
                    if not math.isfinite(parsed_tft):
                        tft_degraded = True
                        degraded_reasons = ["missing_primary_5d_return"]
                    else:
                        tft_return = parsed_tft
    except Exception as e:
        logger.error(f"Failed to load TFT snapshot for consensus: {e}")
        tft_degraded = True
        degraded_reasons = ["tft_snapshot_lookup_error"]
        tft_return = 0.0

    # 2. Get XGBoost analysis (latest 1D diagnostic snapshot)
    xgb_return = 0.0
    try:
        with SessionLocal() as session:
            snapshot = session.query(AnalysisSnapshot).filter(
                AnalysisSnapshot.symbol == symbol
            ).order_by(AnalysisSnapshot.generated_at.desc()).first()
            if snapshot and isinstance(snapshot.report_json, dict):
                raw_xgb = snapshot.report_json.get("predicted_return", 0.0)
                if raw_xgb is not None:
                    parsed_xgb = float(raw_xgb)
                    if math.isfinite(parsed_xgb):
                        xgb_return = parsed_xgb
    except Exception as e:
        logger.error(f"Failed to get XGBoost analysis for consensus: {e}")

    # 3. Calculate consensus using 1D XGBoost diagnostic vs primary 5D TFT (no magic bias offset)
    result = ensemble_directional_vote(xgb_return, tft_return, xgb_bias_correction=0.0)
    result["tft_horizon"] = "none" if tft_degraded else "5D"
    result["xgb_horizon"] = "1D"
    result["tft_degraded"] = tft_degraded
    result["degraded_reasons"] = degraded_reasons
    return result


@app.get(
    "/api/models/tft/summary",
    response_model=TFTModelSummaryResponse,
    summary="Get TFT model training summary",
    description="Returns training metrics, quality gate results, and feature importance."
)
async def get_tft_summary(
    symbol: str = Query(default=TARGET_SYMBOL, description="Target symbol")
):
    from app.models import TFTModelMetadata
    from app.quality_gate import (
        evaluate_quality_gate_metric_warnings,
        evaluate_quality_gate_metrics,
    )
    import json
    
    import math

    def _safe_json_load(raw: Optional[str]) -> dict:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _numeric_map(data: dict) -> dict:
        out: dict[str, float] = {}
        for k, v in data.items():
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(num) or math.isinf(num):
                continue
            out[k] = num
        return out

    def _importance_entries(weights: dict) -> list[dict]:
        from .features import describe_feature

        entries = []
        dropped: list[str] = []
        for feat, imp in weights.items():
            try:
                importance_value = float(imp)
                if not math.isfinite(importance_value):
                    raise ValueError("non-finite importance")
            except (TypeError, ValueError):
                # One malformed entry must not discard the whole VSN map;
                # record it and keep the rest.
                dropped.append(str(feat))
                continue
            meta_desc = describe_feature(feat)
            entries.append({
                "feature": feat,
                "importance": importance_value,
                "label": meta_desc["label"],
                "description": meta_desc["description"],
                "category": meta_desc["category"],
                "time_horizon": meta_desc.get("time_horizon", ""),
            })
        if dropped:
            logger.warning(
                "Dropped %d malformed TFT variable-importance weight(s): %s",
                len(dropped),
                ", ".join(dropped[:10]),
            )
        entries.sort(key=lambda x: x["importance"], reverse=True)
        return entries[:20]

    def _build_variable_importance(meta) -> tuple[list[dict], str | None]:
        """Return (entries, method) — the source that actually produced the top list.

        VSN encoder weights and MRMR scores are different quantities that share
        one response field, so the method is reported explicitly
        (``vsn_encoder`` / ``mrmr`` / ``None`` when unavailable).
        """
        # Prefer the VSN encoder importance persisted at promotion time; rows
        # from before that change (or a malformed payload) fall back to the
        # latest MRMR artifact.
        persisted_importance = _safe_json_load(meta.importance_json)
        encoder_importance = persisted_importance.get("encoder")
        if isinstance(encoder_importance, dict) and encoder_importance:
            try:
                entries = _importance_entries(encoder_importance)
                if entries:
                    return entries, "vsn_encoder"
            except Exception as e:
                logger.warning(
                    f"Could not parse persisted TFT variable importance: {e}"
                )

        variable_importance = []
        try:
            import pathlib

            artifact_dir = pathlib.Path(config.get("feature_store", {}).get("artifact_dir", "artifacts/feature_store"))
            mrmr_path = artifact_dir / "latest" / "mrmr_results.json"
            if mrmr_path.exists():
                mrmr_data = json.loads(mrmr_path.read_text(encoding="utf-8"))
                variable_importance = _importance_entries(mrmr_data.get("scores", {}))
        except Exception as e:
            logger.warning(f"Could not load variable importance: {e}")
            variable_importance = []
        method = "mrmr" if variable_importance else None
        return variable_importance, method

    with SessionLocal() as session:
        # This endpoint describes the active/promoted model. Rejected candidate
        # metrics remain in the GitHub run artifact and must never replace the
        # last known-good DB row shown by the production UI.
        meta = (
            session.query(TFTModelMetadata)
            .filter(
                TFTModelMetadata.symbol == symbol,
                TFTModelMetadata.quality_gate_passed.is_(True),
            )
            .order_by(TFTModelMetadata.trained_at.desc())
            .first()
        )
        if not meta:
            raise HTTPException(
                status_code=404,
                detail=f"No quality-gate-passed TFT model metadata found for {symbol}",
            )

        config = _safe_json_load(meta.config_json)
        metrics_raw = _safe_json_load(meta.metrics_json)
        metrics = _numeric_map(metrics_raw)

        variable_importance, variable_importance_method = _build_variable_importance(meta)

        def _opt_float(val: Any, default: Optional[float] = None) -> Optional[float]:
            if val is None:
                return default
            try:
                num = float(val)
                return num if math.isfinite(num) else default
            except (TypeError, ValueError):
                return default

        da = _opt_float(metrics.get("directional_accuracy"), 0.5)
        sharpe = _opt_float(metrics.get("sharpe_ratio"), 0.0)
        vr = _opt_float(metrics.get("variance_ratio"), 1.0)
        tail_capture = metrics.get("tail_capture_rate")
        quantile_crossing = metrics.get("quantile_crossing_rate")
        median_gap_max = metrics.get("median_sort_gap_max")
        weekly_da = metrics.get("weekly_directional_accuracy")
        weekly_mr = metrics.get("weekly_magnitude_ratio")
        weekly_tail = metrics.get("weekly_tail_capture_rate")
        weekly_pi80 = metrics.get("weekly_pi80_coverage")
        weekly_pi80_width_ratio = metrics.get("weekly_pi80_width_ratio")
        weekly_pi96 = metrics.get("weekly_pi96_coverage")
        weekly_pi96_width_ratio = metrics.get("weekly_pi96_width_ratio")
        weekly_qcross = metrics.get("weekly_quantile_crossing_rate")
        weekly_sorted_qcross = metrics.get("weekly_sorted_quantile_crossing_rate")
        weekly_ordered_qcross = metrics.get("weekly_ordered_quantile_crossing_rate")
        weekly_gap = metrics.get("weekly_median_sort_gap_max")
        weekly_samples = metrics.get("weekly_sample_count")
        weekly_pred_pos = metrics.get("weekly_pred_positive_rate")
        weekly_actual_pos = metrics.get("weekly_actual_positive_rate")
        weekly_raw_mr = metrics.get("weekly_raw_magnitude_ratio")
        weekly_bound_rate = metrics.get("weekly_median_bound_applied_rate")
        weekly_cap = metrics.get("weekly_median_cap")
        weekly_sharpe = metrics.get("weekly_sharpe_ratio")
        weekly_sharpe_hac = metrics.get("weekly_sharpe_ratio_hac")
        weekly_sortino = metrics.get("weekly_sortino_ratio")
        weekly_mae_vs_naive_zero = metrics.get("weekly_mae_vs_naive_zero")
        weekly_pinball_loss = metrics.get("weekly_pinball_loss")
        weekly_no_sharpe = metrics.get("weekly_non_overlapping_sharpe")
        weekly_no_da = metrics.get("weekly_non_overlapping_da")
        weekly_no_n = metrics.get("weekly_non_overlapping_n")

        passed, reasons = evaluate_quality_gate_metrics(metrics)
        warnings = evaluate_quality_gate_metric_warnings(metrics)

        gate_metrics = {
            "da": da if da is not None else 0.5,
            "sharpe": sharpe if sharpe is not None else 0.0,
            "vr": vr if vr is not None else 1.0,
        }
        if (tail_val := _opt_float(tail_capture)) is not None:
            gate_metrics["tail_capture"] = tail_val
        if (qc_val := _opt_float(quantile_crossing)) is not None:
            gate_metrics["quantile_crossing_rate"] = qc_val
        if (gap_val := _opt_float(median_gap_max)) is not None:
            gate_metrics["median_sort_gap_max"] = gap_val
        for name, value in {
            "weekly_directional_accuracy": weekly_da,
            "weekly_magnitude_ratio": weekly_mr,
            "weekly_tail_capture_rate": weekly_tail,
            "weekly_pi80_coverage": weekly_pi80,
            "weekly_pi80_width_ratio": weekly_pi80_width_ratio,
            "weekly_pi96_coverage": weekly_pi96,
            "weekly_pi96_width_ratio": weekly_pi96_width_ratio,
            "weekly_quantile_crossing_rate": weekly_qcross,
            "weekly_sorted_quantile_crossing_rate": weekly_sorted_qcross,
            "weekly_ordered_quantile_crossing_rate": weekly_ordered_qcross,
            "weekly_median_sort_gap_max": weekly_gap,
            "weekly_sample_count": weekly_samples,
            "weekly_pred_positive_rate": weekly_pred_pos,
            "weekly_actual_positive_rate": weekly_actual_pos,
            "weekly_raw_magnitude_ratio": weekly_raw_mr,
            "weekly_median_bound_applied_rate": weekly_bound_rate,
            "weekly_median_cap": weekly_cap,
            "weekly_sharpe_ratio": weekly_sharpe,
            "weekly_sharpe_ratio_hac": weekly_sharpe_hac,
            "weekly_sortino_ratio": weekly_sortino,
            "weekly_mae_vs_naive_zero": weekly_mae_vs_naive_zero,
            "weekly_pinball_loss": weekly_pinball_loss,
            "weekly_non_overlapping_sharpe": weekly_no_sharpe,
            "weekly_non_overlapping_da": weekly_no_da,
            "weekly_non_overlapping_n": weekly_no_n,
        }.items():
            parsed = _opt_float(value)
            if parsed is not None:
                gate_metrics[name] = parsed

        return {
            "symbol": symbol,
            "trained_at": meta.trained_at.isoformat() if meta.trained_at else None,
            "checkpoint_path": meta.checkpoint_path,
            "config": config,
            "metrics": metrics,
            "variable_importance": variable_importance,
            "variable_importance_method": variable_importance_method,
            "quality_gate": {
                "passed": passed,
                "reasons": reasons,
                "warnings": warnings,
                "metrics": gate_metrics,
            }
        }


def _normalize_backtest_summary(summary: Optional[dict]) -> dict:
    """Populate top-level validation metrics for ValidationPage from nested report blocks."""
    normalized = dict(summary) if isinstance(summary, dict) else {}
    tft_asro = normalized.get("tft_asro") if isinstance(normalized.get("tft_asro"), dict) else {}
    wf = normalized.get("tft_walkforward") if isinstance(normalized.get("tft_walkforward"), dict) else {}
    champ = normalized.get("champion") if isinstance(normalized.get("champion"), dict) else {}
    primary = tft_asro or champ

    defaults = {
        "directional_accuracy": primary.get("directional_accuracy", wf.get("mean_da")),
        "sharpe_ratio": primary.get("sharpe_ratio", wf.get("mean_sharpe")),
        "mae": primary.get("mae", wf.get("mean_mae")),
        "rmse": primary.get("rmse"),
        "variance_ratio": wf.get("mean_vr"),
        "mae_vs_naive_zero": primary.get("mae_vs_naive_zero", wf.get("mean_mae_vs_naive_zero")),
        "mean_da": wf.get("mean_da", primary.get("directional_accuracy")),
        "mean_sharpe": wf.get("mean_sharpe", primary.get("sharpe_ratio")),
        "mean_mae": wf.get("mean_mae", primary.get("mae")),
        "mean_vr": wf.get("mean_vr"),
        "n_windows": wf.get("n_windows"),
        "total_samples": wf.get("total_samples", primary.get("n_predictions")),
    }
    for key, val in defaults.items():
        if normalized.get(key) is None and val is not None:
            normalized[key] = val
    return normalized


@app.get(
    "/api/models/tft/backtest/latest",
    response_model=BacktestReportResponse,
    summary="Get latest backtest report",
    description=(
        "Returns the latest TFT walk-forward backtest results and Theta "
        "comparison. Prefers DB-persisted TFT reports; falls back to "
        "filesystem artifacts. Returns a structured empty state (HTTP 200 "
        "with available=false) when no TFT report has been produced yet, so "
        "the frontend can render a clean zero-state instead of surfacing "
        "a 404 error or mixing 1D XGBoost challenger reports."
    ),
)
async def get_latest_backtest(symbol: str = Query(default=TARGET_SYMBOL, description="Target symbol")):
    import pathlib
    import json as _json

    from app.models import BacktestReport

    empty_payload = {
        "available": False,
        "message": "No TFT backtest runs yet. Run `python -m backend.backtest.runner --include-tft` to generate one.",
        "report_date": None,
        "summary_metrics": {},
        "window_metrics": [],
        "theta_comparison": {},
        "verdict": None,
    }

    # 1. Serve strictly horizon-matched TFT walk-forward DB reports (`tft_vs_xgb` /
    #    `tft_walk_forward`); never fall back to 1D `xgb_challenger` rows.
    try:
        with SessionLocal() as session:
            row = (
                session.query(BacktestReport)
                .filter(
                    BacktestReport.symbol == symbol,
                    BacktestReport.report_kind.in_(("tft_vs_xgb", "tft_walk_forward")),
                )
                .order_by(BacktestReport.generated_at.desc())
                .first()
            )
            if row is not None:
                return {
                    "available": True,
                    "message": None,
                    "report_date": row.generated_at.isoformat() if row.generated_at else None,
                    "summary_metrics": _normalize_backtest_summary(row.summary_json),
                    "window_metrics": row.windows_json or [],
                    "theta_comparison": row.theta_comparison_json or {},
                    "verdict": row.verdict,
                }
    except Exception as e:
        logger.warning(f"BacktestReport table read failed, falling back to FS: {e}")

    # 2. Fallback: legacy filesystem artifact (local dev)
    backtest_dir = pathlib.Path("artifacts/backtest")
    if backtest_dir.exists():
        reports = list(backtest_dir.glob("backtest_*.json"))
        if reports:
            latest_report_path = max(reports, key=lambda p: p.stat().st_mtime)
            try:
                data = _json.loads(latest_report_path.read_text(encoding="utf-8"))
                tft_bt = data.get("tft_backtest", {})
                comp = data.get("baseline_comparison", {})
                return {
                    "available": True,
                    "message": None,
                    "report_date": data.get("timestamp") or data.get("generated_at"),
                    "summary_metrics": tft_bt.get("summary", {}),
                    "window_metrics": tft_bt.get("windows", []),
                    "theta_comparison": comp,
                    "verdict": comp.get("verdict"),
                }
            except Exception as e:
                logger.error(f"Error reading backtest report: {e}")

    # 3. Empty state (no 404, no error)
    return empty_payload


# =============================================================================
# Sentiment Summary — Stable, DB-backed, NO LLM on the hot path.
# =============================================================================
#
# Architecture contract (frontend should depend on this shape forever):
#   - `index`:          blended daily sentiment in [-1, +1]
#   - `label`:          Bullish / Neutral / Bearish (derived from `index`)
#   - `source`:         which aggregate layer produced the value
#                       ("daily_v2" | "rolling_v2" | "legacy_v1" | "none")
#   - `components`:     breakdown of LLM vs FinBERT vs rule_sign contributions
#   - `trend_7d`:       list of {date, index, news_count} for sparkline
#   - `recent_articles`: a small sample of latest processed headlines
#   - `data_freshness`: {oldest, newest, age_hours, article_count_24h,
#                         window_start, window_days, article_count_window}
#
# This endpoint NEVER calls an LLM. Commentary generation (which does use
# OpenRouter) is pipeline-driven and cached in `AICommentary`.
# =============================================================================

@app.get(
    "/api/sentiment/summary",
    summary="Stable sentiment summary (DB-backed, no LLM on hot path)",
    description=(
        "Returns a hybrid sentiment summary that blends FinBERT, rule-based "
        "commodity heuristics and cached LLM impact scores. Falls back "
        "gracefully when individual sources are missing."
    ),
)
async def get_sentiment_summary(
    days: int = Query(default=7, ge=1, le=30, description="Trend window in days"),
    recent_limit: int = Query(default=6, ge=1, le=20, description="Recent headlines to include"),
):
    from sqlalchemy import desc, func, or_

    # The label is the product's classification of the index (shared balance
    # band): the dashboard renders it next to the raw number, and every other
    # layer reads the same classification.
    _label = classify_sentiment

    with SessionLocal() as session:
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(days=days)
        window_end = now + timedelta(days=3)

        # ---- 1) Preferred source: DailySentimentV2 (commodity-aware) ----
        v2_rows = (
            session.query(
                DailySentimentV2.date,
                DailySentimentV2.sentiment_index,
                DailySentimentV2.news_count,
                DailySentimentV2.avg_confidence,
            )
            .filter(
                DailySentimentV2.date >= window_start,
                DailySentimentV2.date <= window_end,
            )
            .order_by(DailySentimentV2.date.asc())
            .all()
        )

        # ---- 2) Component breakdown from NewsSentimentV2 (same window) ----
        # Published date lives on NewsRaw, so we join processed → raw.
        component_rows = (
            session.query(
                func.avg(NewsSentimentV2.impact_score_llm).label("avg_llm"),
                func.avg(NewsSentimentV2.finbert_pos - NewsSentimentV2.finbert_neg).label("avg_finbert"),
                func.avg(NewsSentimentV2.rule_sign).label("avg_rule"),
                func.avg(NewsSentimentV2.confidence_calibrated).label("avg_conf"),
                func.avg(NewsSentimentV2.relevance_score).label("avg_rel"),
                func.count(NewsSentimentV2.id).label("n"),
            )
            .join(NewsProcessed, NewsProcessed.id == NewsSentimentV2.news_processed_id)
            .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
            .filter(
                NewsRaw.published_at >= window_start,
                NewsRaw.published_at <= window_end,
                NewsProcessed.duplicate_of_id.is_(None),
                NewsSentimentV2.horizon_days == max(1, int(get_settings().sentiment_horizon_days)),
                or_(
                    NewsSentimentV2.event_type.is_(None),
                    NewsSentimentV2.event_type != "non_copper",
                ),
            )
            .one()
        )

        # ---- 3) Pick the freshest possible index ----
        from app.state_machines import SentimentSummarySource
        index_val: float = 0.0
        source = SentimentSummarySource.NONE.value
        avg_confidence: Optional[float] = None

        if v2_rows:
            latest_v2 = v2_rows[-1]
            index_val = float(latest_v2.sentiment_index or 0.0)
            avg_confidence = float(latest_v2.avg_confidence or 0.0) if latest_v2.avg_confidence is not None else None
            source = SentimentSummarySource.DAILY_V2.value
        elif component_rows and component_rows.n and component_rows.n > 0:
            # No daily aggregate yet — fall back to rolling per-article avg
            llm = float(component_rows.avg_llm or 0.0)
            fb = float(component_rows.avg_finbert or 0.0)
            rule = float(component_rows.avg_rule or 0.0)
            index_val = 0.5 * llm + 0.3 * fb + 0.2 * rule
            avg_confidence = float(component_rows.avg_conf or 0.0)
            source = SentimentSummarySource.ROLLING_V2.value
        else:
            # Last-ditch fallback: legacy DailySentiment
            legacy = (
                session.query(DailySentiment)
                .order_by(DailySentiment.date.desc())
                .first()
            )
            if legacy is not None:
                index_val = float(legacy.sentiment_index or 0.0)
                source = SentimentSummarySource.LEGACY_V1.value

        # ---- 4) Build trend series for sparkline ----
        trend_7d = [
            {
                "date": r.date.isoformat() if r.date else None,
                "index": float(r.sentiment_index or 0.0),
                "news_count": int(r.news_count or 0),
            }
            for r in v2_rows
        ]

        # ---- 5) Recent articles (hybrid: raw news + processed + V2 score) ----
        recent_q = (
            _news_projection_query(session)
            .filter(NewsRaw.published_at >= window_start)
            .order_by(desc(NewsRaw.published_at))
            .limit(recent_limit)
            .all()
        )
        recent_articles = []
        for row in recent_q:
            raw, proc, score = _unpack_news_projection_row(row)
            recent_articles.append({
                "title": getattr(raw, "title", None) or getattr(proc, "canonical_title", None) or "",
                "source": getattr(raw, "source", None),
                "url": getattr(raw, "url", None),
                "published_at": raw.published_at.isoformat() if getattr(raw, "published_at", None) else None,
                "sentiment": {
                    "label": score.label if score else None,
                    "final_score": float(score.final_score) if score else None,
                    "relevance": float(score.relevance_score) if score else None,
                    "confidence": float(score.confidence_calibrated) if score else None,
                    "event_type": score.event_type if score else None,
                } if score else None,
            })

        # ---- 6) Data freshness (lives on NewsRaw, not Processed) ----
        freshness_q = session.query(
            func.min(NewsRaw.published_at).label("oldest"),
            func.max(NewsRaw.published_at).label("newest"),
            func.count(NewsRaw.id).label("n_total"),
        ).filter(
            NewsRaw.published_at >= (now - timedelta(hours=24)),
            NewsRaw.published_at <= window_end,
        ).one()

        window_freshness_q = session.query(
            func.count(NewsRaw.id).label("n_total"),
        ).filter(
            NewsRaw.published_at >= window_start,
            NewsRaw.published_at <= window_end,
        ).one()

        newest = freshness_q.newest
        if newest is not None and newest.tzinfo is None:
            newest = newest.replace(tzinfo=timezone.utc)
        age_hours = ((now - newest).total_seconds() / 3600.0) if newest else None

        from app.catalyst_radar import build_catalyst_radar

        catalyst_radar = build_catalyst_radar(session, now=now)

        prior_vals = [float(r.sentiment_index or 0.0) for r in v2_rows[:-1][-5:]]
        sentiment_momentum_5d = (
            round(float(index_val) - (sum(prior_vals) / len(prior_vals)), 4)
            if prior_vals
            else 0.0
        )
        crowding_regime = (
            "CROWDED_BULLISH"
            if float(index_val) >= 0.30
            else ("CROWDED_BEARISH" if float(index_val) <= -0.30 else "BALANCED")
        )

        return {
            "index": round(float(index_val), 4),
            "label": _label(index_val),
            "source": source,
            "components": {
                "llm_impact_avg": float(component_rows.avg_llm) if component_rows.avg_llm is not None else None,
                "finbert_pn_avg": float(component_rows.avg_finbert) if component_rows.avg_finbert is not None else None,
                "rule_sign_avg": float(component_rows.avg_rule) if component_rows.avg_rule is not None else None,
                "avg_confidence": avg_confidence,
                "avg_relevance": float(component_rows.avg_rel) if component_rows.avg_rel is not None else None,
                "sample_size": int(component_rows.n or 0),
            },
            "signal_context": {
                "sentiment_momentum_5d": sentiment_momentum_5d,
                "crowding_regime": crowding_regime,
                "contrarian_caution": bool(abs(float(index_val)) >= 0.30),
                "copper_articles_window": int(component_rows.n or 0),
            },
            "trend": trend_7d,
            "recent_articles": recent_articles,
            "data_freshness": {
                "newest": newest.isoformat() if newest else None,
                "oldest": freshness_q.oldest.isoformat() if freshness_q.oldest else None,
                "age_hours": round(age_hours, 2) if age_hours is not None else None,
                "article_count_24h": int(freshness_q.n_total or 0),
                "window_start": window_start.isoformat(),
                "window_days": int(days),
                "article_count_window": int(window_freshness_q.n_total or 0),
            },
            "catalyst_radar": catalyst_radar,
            "generated_at": now.isoformat(),
        }


@app.get(
    "/api/news/catalysts",
    response_model=CatalystRadarResponse,
    summary="Multi-source 0-72h exogenous copper catalyst radar",
    description=(
        "Clusters high-impact, high-relevance NewsSentimentV2 items by event_type "
        "and highlights corroborated exogenous supply/policy/inventory shocks."
    ),
)
async def get_news_catalysts(
    window_hours: int = Query(default=72, ge=12, le=168, description="Lookback window in hours"),
):
    from app.catalyst_radar import build_catalyst_radar

    with SessionLocal() as session:
        return build_catalyst_radar(session, window_hours=window_hours)


# =============================================================================
# News intelligence endpoints
# =============================================================================
#
# Serves the Overview right-sidebar news feed. Reads from the news_raw/
# news_processed/news_sentiments_v2 pipeline the daily worker already fills —
# no LLM is invoked on the hot path.
#
# Source taxonomy:
#   * channel   = ingestion channel (NewsRaw.source): "google_news" | "newsapi"
#   * publisher = original publisher (raw_payload.source): Reuters, Mining.com…
# =============================================================================

_news_list_cache: dict[tuple, tuple[float, dict]] = {}
_news_stats_cache: dict[tuple, tuple[float, dict]] = {}
_NEWS_LIST_TTL_S = 60.0
_NEWS_STATS_TTL_S = 120.0
_VALID_LABELS = {"BULLISH", "BEARISH", "NEUTRAL"}


@dataclass(frozen=True)
class _NewsSentimentProjection:
    label: Optional[str]
    final_score: Optional[float]
    impact_score_llm: Optional[float]
    confidence_calibrated: Optional[float]
    relevance_score: Optional[float]
    event_type: Optional[str]
    finbert_pos: Optional[float]
    finbert_neu: Optional[float]
    finbert_neg: Optional[float]
    reasoning_json: Optional[str]
    scored_at: Optional[datetime]


def _news_projection_query(session, horizon_days: Optional[int] = None):
    """
    Build a backward-compatible query for news + sentiment.

    We intentionally project only stable legacy sentiment columns so this
    endpoint keeps working even before weekly-contract migrations are applied
    on older databases.
    """
    if horizon_days is None:
        horizon_days = max(1, int(get_settings().sentiment_horizon_days))
    return (
        session.query(
            NewsRaw,
            NewsProcessed,
            NewsSentimentV2.id.label("sent_id"),
            NewsSentimentV2.label.label("sent_label"),
            NewsSentimentV2.final_score.label("sent_final_score"),
            NewsSentimentV2.impact_score_llm.label("sent_impact_score_llm"),
            NewsSentimentV2.confidence_calibrated.label("sent_confidence_calibrated"),
            NewsSentimentV2.relevance_score.label("sent_relevance_score"),
            NewsSentimentV2.event_type.label("sent_event_type"),
            NewsSentimentV2.finbert_pos.label("sent_finbert_pos"),
            NewsSentimentV2.finbert_neu.label("sent_finbert_neu"),
            NewsSentimentV2.finbert_neg.label("sent_finbert_neg"),
            NewsSentimentV2.reasoning_json.label("sent_reasoning_json"),
            NewsSentimentV2.scored_at.label("sent_scored_at"),
        )
        .join(NewsProcessed, NewsProcessed.raw_id == NewsRaw.id)
        .outerjoin(
            NewsSentimentV2,
            (NewsSentimentV2.news_processed_id == NewsProcessed.id)
            & (NewsSentimentV2.horizon_days == horizon_days),
        )
        .filter(NewsProcessed.duplicate_of_id.is_(None))
    )


def _unpack_news_projection_row(row):
    if len(row) == 3:
        return row

    raw = row[0]
    processed = row[1]
    sent_id = row[2]
    sentiment = None
    if sent_id is not None:
        sentiment = _NewsSentimentProjection(
            label=row[3],
            final_score=float(row[4]) if row[4] is not None else None,
            impact_score_llm=float(row[5]) if row[5] is not None else None,
            confidence_calibrated=float(row[6]) if row[6] is not None else None,
            relevance_score=float(row[7]) if row[7] is not None else None,
            event_type=row[8],
            finbert_pos=float(row[9]) if row[9] is not None else None,
            finbert_neu=float(row[10]) if row[10] is not None else None,
            finbert_neg=float(row[11]) if row[11] is not None else None,
            reasoning_json=row[12],
            scored_at=row[13],
        )
    return raw, processed, sentiment


def _extract_publisher(raw_payload) -> Optional[str]:
    """Pull the original publisher name out of a NewsRaw.raw_payload blob."""
    if not raw_payload:
        return None
    if isinstance(raw_payload, str):
        try:
            import json as _json
            raw_payload = _json.loads(raw_payload)
        except (ValueError, TypeError):
            return None
    if not isinstance(raw_payload, dict):
        return None
    src = raw_payload.get("source")
    if isinstance(src, dict):
        name = src.get("name") or src.get("title")
        return str(name) if name else None
    if isinstance(src, str) and src.strip():
        return src.strip()
    name = raw_payload.get("publisher") or raw_payload.get("author")
    return str(name) if name else None


def _build_news_sentiment_block(sent: Optional[_NewsSentimentProjection]) -> Optional[NewsSentimentBlock]:
    if sent is None:
        return None
    metadata: dict = {}
    try:
        metadata = json.loads(sent.reasoning_json or "{}")
        if not isinstance(metadata, dict):
            metadata = {}
    except (TypeError, ValueError):
        metadata = {}
    finbert_available = metadata.get("finbert_available", True)
    return NewsSentimentBlock(
        label=sent.label,
        final_score=float(sent.final_score) if sent.final_score is not None else None,
        impact_score_llm=float(sent.impact_score_llm) if sent.impact_score_llm is not None else None,
        confidence=float(sent.confidence_calibrated) if sent.confidence_calibrated is not None else None,
        relevance=float(sent.relevance_score) if sent.relevance_score is not None else None,
        event_type=sent.event_type,
        finbert=(
            NewsFinbertProbs(
                pos=float(sent.finbert_pos),
                neu=float(sent.finbert_neu),
                neg=float(sent.finbert_neg),
            )
            if finbert_available and all(v is not None for v in (sent.finbert_pos, sent.finbert_neu, sent.finbert_neg))
            else None
        ),
        reasoning=_extract_reasoning_text(sent.reasoning_json),
        scored_at=sent.scored_at.isoformat() if sent.scored_at else None,
        scoring_mode="deterministic_fallback" if metadata.get("fallback_used") else "llm",
        model_name=metadata.get("llm_model"),
        fallback_reason=metadata.get("fallback_reason"),
    )


def _completed_pipeline_cache_version(session) -> str:
    try:
        latest = (
            session.query(PipelineRunMetrics.run_id)
            .filter(PipelineRunMetrics.status.in_(("success", "degraded")))
            .order_by(PipelineRunMetrics.run_completed_at.desc())
            .first()
        )
        return str(latest[0]) if latest else "no-completed-run"
    except Exception:
        return "no-completed-run"


def _extract_reasoning_text(reasoning_json: Optional[str]) -> Optional[str]:
    """Pull a short human-readable rationale out of the cached JSON blob."""
    if not reasoning_json:
        return None
    try:
        import json as _json
        blob = _json.loads(reasoning_json)
    except (ValueError, TypeError):
        return str(reasoning_json)[:500] if reasoning_json else None
    if isinstance(blob, dict):
        for key in ("reasoning", "rationale", "summary", "explanation"):
            val = blob.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:500]
        return None
    if isinstance(blob, str):
        return blob[:500]
    return None


@app.get(
    "/api/news",
    response_model=NewsListResponse,
    summary="Paginated news feed with sentiment annotations",
)
async def get_news_feed(
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
    since_hours: int = Query(default=48, ge=1, le=168),
    label: str = Query(default="all"),
    event_type: str = Query(default="all"),
    min_relevance: float = Query(default=0.0, ge=0.0, le=1.0),
    channel: str = Query(default="all"),
    publisher: Optional[str] = Query(default=None, max_length=200),
    search: Optional[str] = Query(default=None, max_length=200),
    as_of: Optional[datetime] = Query(default=None, description="Stable pagination cutoff from the first page"),
):
    from sqlalchemy import desc as _desc

    filters_echo = {
        "limit": limit,
        "offset": offset,
        "since_hours": since_hours,
        "label": label,
        "event_type": event_type,
        "min_relevance": min_relevance,
        "channel": channel,
        "publisher": publisher,
        "search": search,
    }
    label_upper = label.upper()
    if label_upper != "ALL" and label_upper not in _VALID_LABELS:
        raise HTTPException(status_code=400, detail=f"Invalid label '{label}'")

    with SessionLocal() as session:
        now = datetime.now(timezone.utc)
        # Bucket omitted as_of to a 60-second window so subsequent requests share cache hits
        stable_as_of = as_of or now.replace(second=0, microsecond=0)
        if stable_as_of.tzinfo is None:
            stable_as_of = stable_as_of.replace(tzinfo=timezone.utc)
        cutoff = stable_as_of - timedelta(hours=since_hours)
        cache_key = tuple(sorted({**filters_echo, "as_of": stable_as_of.isoformat(), "pipeline": _completed_pipeline_cache_version(session)}.items()))
        now_ts = now.timestamp()
        cached = _news_list_cache.get(cache_key)
        if cached and (now_ts - cached[0]) < _NEWS_LIST_TTL_S:
            return cached[1]

        q = _news_projection_query(session).filter(
            NewsRaw.published_at >= cutoff,
            NewsRaw.fetched_at <= stable_as_of,
        )

        if channel.lower() != "all":
            q = q.filter(NewsRaw.source == channel)
        if event_type.lower() != "all":
            q = q.filter(NewsSentimentV2.event_type == event_type)
        if label_upper != "ALL":
            q = q.filter(NewsSentimentV2.label == label_upper)
        if min_relevance > 0:
            q = q.filter(NewsSentimentV2.relevance_score >= min_relevance)
        if search:
            pattern = f"%{search}%"
            q = q.filter(
                or_(
                    NewsRaw.title.ilike(pattern),
                    NewsProcessed.translations_json.ilike(pattern),
                )
            )
        if publisher and publisher.strip():
            q = q.filter(NewsRaw.publisher.ilike(f"%{publisher.strip()}%"))

        data_as_of_value = q.order_by(None).with_entities(
            func.max(NewsSentimentV2.scored_at)
        ).scalar()
        q = q.order_by(_desc(NewsRaw.published_at), _desc(NewsProcessed.id))
        total = q.count()
        page_rows = q.offset(offset).limit(limit).all()

        items: list[NewsItem] = []
        for row in page_rows:
            raw, processed, sentiment = _unpack_news_projection_row(row)
            items.append(
                NewsItem(
                    id=int(processed.id),
                    raw_id=int(raw.id),
                    title=str(raw.title or ""),
                    description=str(raw.description or "") or None,
                    url=str(raw.url or "") or None,
                    channel=str(raw.source or "unknown"),
                    publisher=getattr(raw, "publisher", None) or _extract_publisher(raw.raw_payload),
                    source_feed=str(raw.source_feed or "") or None,
                    published_at=raw.published_at.isoformat() if raw.published_at else None,
                    fetched_at=raw.fetched_at.isoformat() if raw.fetched_at else None,
                    language=str(processed.language or "") or None,
                    sentiment=_build_news_sentiment_block(sentiment),
                    translations=parse_news_translations(getattr(processed, "translations_json", None)),
                )
            )

        response = NewsListResponse(
            items=items,
            total=int(total),
            limit=limit,
            offset=offset,
            has_more=(offset + limit) < int(total),
            generated_at=now.isoformat(),
            as_of=stable_as_of.isoformat(),
            data_as_of=data_as_of_value.isoformat() if data_as_of_value else None,
            filters=filters_echo,
        )

    payload = response.model_dump()
    _news_list_cache[cache_key] = (now_ts, payload)
    # Trim cache to avoid unbounded growth.
    if len(_news_list_cache) > 128:
        oldest = sorted(_news_list_cache.items(), key=lambda kv: kv[1][0])[: len(_news_list_cache) - 128]
        for k, _ in oldest:
            _news_list_cache.pop(k, None)
    return payload


@app.get(
    "/api/news/stats",
    response_model=NewsStatsResponse,
    summary="Aggregate stats for the news sidebar header",
)
async def get_news_stats(
    since_hours: int = Query(default=24, ge=1, le=168),
    label: str = Query(default="all"),
    event_type: str = Query(default="all"),
    min_relevance: float = Query(default=0.0, ge=0.0, le=1.0),
    channel: str = Query(default="all"),
    publisher: Optional[str] = Query(default=None, max_length=200),
    search: Optional[str] = Query(default=None, max_length=200),
):
    from sqlalchemy import desc as _desc

    filters_echo = {
        "since_hours": since_hours,
        "label": label,
        "event_type": event_type,
        "min_relevance": min_relevance,
        "channel": channel,
        "publisher": publisher,
        "search": search,
    }
    label_upper = label.upper()
    if label_upper != "ALL" and label_upper not in _VALID_LABELS:
        raise HTTPException(status_code=400, detail=f"Invalid label '{label}'")

    with SessionLocal() as session:
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=since_hours)
        cache_key = tuple(sorted({**filters_echo, "pipeline": _completed_pipeline_cache_version(session)}.items()))
        now_ts = now.timestamp()
        cached = _news_stats_cache.get(cache_key)
        if cached and (now_ts - cached[0]) < _NEWS_STATS_TTL_S:
            return cached[1]

        q = _news_projection_query(session).filter(NewsRaw.published_at >= cutoff)

        if channel.lower() != "all":
            q = q.filter(NewsRaw.source == channel)
        if event_type.lower() != "all":
            q = q.filter(NewsSentimentV2.event_type == event_type)
        if label_upper != "ALL":
            q = q.filter(NewsSentimentV2.label == label_upper)
        if min_relevance > 0:
            q = q.filter(NewsSentimentV2.relevance_score >= min_relevance)
        if search:
            pattern = f"%{search}%"
            q = q.filter(
                or_(
                    NewsRaw.title.ilike(pattern),
                    NewsProcessed.translations_json.ilike(pattern),
                )
            )
        if publisher and publisher.strip():
            q = q.filter(NewsRaw.publisher.ilike(f"%{publisher.strip()}%"))

        q = q.order_by(_desc(NewsRaw.published_at))

        rows = q.all()

        label_dist: dict[str, int] = {"BULLISH": 0, "BEARISH": 0, "NEUTRAL": 0}
        event_dist: dict[str, int] = {}
        channel_dist: dict[str, int] = {}
        publisher_acc: dict[str, dict[str, float]] = {}
        score_sum = 0.0
        conf_sum = 0.0
        rel_sum = 0.0
        scored_count = 0
        total = len(rows)

        for row in rows:
            raw, _processed, sent = _unpack_news_projection_row(row)
            ch = str(raw.source or "unknown")
            channel_dist[ch] = channel_dist.get(ch, 0) + 1
            pub = getattr(raw, "publisher", None) or _extract_publisher(raw.raw_payload)
            if pub:
                acc = publisher_acc.setdefault(pub, {"count": 0, "score_sum": 0.0})
                acc["count"] += 1
                if sent is not None and sent.final_score is not None:
                    acc["score_sum"] += float(sent.final_score)
            if sent is None:
                continue
            scored_count += 1
            if sent.label in label_dist:
                label_dist[sent.label] += 1
            else:
                label_dist[sent.label] = label_dist.get(sent.label, 0) + 1
            etype = sent.event_type or "unknown"
            event_dist[etype] = event_dist.get(etype, 0) + 1
            if sent.final_score is not None:
                score_sum += float(sent.final_score)
            if sent.confidence_calibrated is not None:
                conf_sum += float(sent.confidence_calibrated)
            if sent.relevance_score is not None:
                rel_sum += float(sent.relevance_score)

        top_publishers = sorted(
            (
                {
                    "publisher": name,
                    "count": int(data["count"]),
                    "avg_final_score": (
                        round(float(data["score_sum"]) / float(data["count"]), 4)
                        if data["count"] > 0
                        else 0.0
                    ),
                }
                for name, data in publisher_acc.items()
            ),
            key=lambda item: item["count"],
            reverse=True,
        )[:5]

        response = NewsStatsResponse(
            window_hours=since_hours,
            total_articles=total,
            scored_articles=scored_count,
            label_distribution=label_dist,
            event_type_distribution=event_dist,
            channel_distribution=channel_dist,
            top_publishers=top_publishers,
            avg_final_score=(score_sum / scored_count) if scored_count else None,
            avg_confidence=(conf_sum / scored_count) if scored_count else None,
            avg_relevance=(rel_sum / scored_count) if scored_count else None,
            generated_at=now.isoformat(),
        )

    payload = response.model_dump()
    _news_stats_cache[cache_key] = (now_ts, payload)
    # Bound the filter-combination cache like the news list cache above.
    if len(_news_stats_cache) > 128:
        overflow = len(_news_stats_cache) - 128
        for stale_key, _ in sorted(_news_stats_cache.items(), key=lambda kv: kv[1][0])[:overflow]:
            _news_stats_cache.pop(stale_key, None)
    return payload


@app.get(
    "/api/news/{processed_id}",
    response_model=NewsItem,
    summary="Full detail for a single news article",
)
async def get_news_item(processed_id: int):
    with SessionLocal() as session:
        row = (
            _news_projection_query(session)
            .filter(NewsProcessed.id == processed_id)
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Article not found")
        raw, processed, sentiment = _unpack_news_projection_row(row)
        return NewsItem(
            id=int(processed.id),
            raw_id=int(raw.id),
            title=str(raw.title or ""),
            description=str(raw.description or "") or None,
            url=str(raw.url or "") or None,
            channel=str(raw.source or "unknown"),
            publisher=getattr(raw, "publisher", None) or _extract_publisher(raw.raw_payload),
            source_feed=str(raw.source_feed or "") or None,
            published_at=raw.published_at.isoformat() if raw.published_at else None,
            fetched_at=raw.fetched_at.isoformat() if raw.fetched_at else None,
            language=str(processed.language or "") or None,
            sentiment=_build_news_sentiment_block(sentiment),
            translations=parse_news_translations(getattr(processed, "translations_json", None)),
        )


@app.get(
    "/api/cuprum/explain-date",
    summary="Cache-first historical session note for Cuprum Recent Memory",
)
async def get_cuprum_explain_date(
    request: Request,
    response: Response,
    date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Session date YYYY-MM-DD"),
    locale: str = Query(default="en", pattern=r"^(en|tr)$", description="Output language (en|tr)"),
    symbol: str = Query(default=TARGET_SYMBOL, max_length=20),
):
    from app.cuprum_memory import explain_cuprum_date

    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded.strip()
        else (request.client.host if request.client else "unknown")
    )
    try:
        with SessionLocal() as session:
            result = await explain_cuprum_date(
                session,
                symbol=symbol.strip() or TARGET_SYMBOL,
                target_date_str=date,
                locale=locale,
                client_ip=client_ip,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get("cached") or result.get("source") == "llm":
        response.headers["Cache-Control"] = "private, max-age=300"
    return result


@app.get("/robots.txt", include_in_schema=False)
async def get_robots_txt() -> Response:
    """Serve robots.txt so crawlers and HF proxy checks do not log 404s."""
    return Response(content="User-agent: *\nDisallow: /api/\n", media_type="text/plain")
