"""
Worker tasks for arq.

This module defines the tasks that the worker executes.
The main task is `run_pipeline` which orchestrates the entire pipeline.

Faz 2: Integrated news_raw/news_processed pipeline with proper
       commit boundaries, metrics tracking, and degraded mode handling.
"""

import asyncio
import logging
import json
import math
import os
import socket
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy.orm import Session

# These imports will be updated as we refactor
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import SessionLocal, get_engine, init_db, ensure_db_initialized, get_db_type
from app.settings import get_settings
from app.models import PipelineRunMetrics
from adapters.db.lock import (
    PIPELINE_LOCK_KEY,
    try_acquire_lock,
    release_lock,
    write_lock_visibility,
    clear_lock_visibility,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Helper functions for metrics tracking
# =============================================================================

def _create_pipeline_lock_connection() -> Optional[Any]:
    """Hold the production advisory lock on a dedicated DB connection.

    Stage code intentionally commits and rolls back many transactions. Keeping
    the session-scoped advisory lock on a separate physical connection makes
    its lifetime independent of ORM transaction/pool behavior.
    """
    if get_db_type() == "postgresql":
        return get_engine().connect()
    return None

def create_run_metrics(
    session: Session,
    run_id: str,
    started_at: datetime,
) -> PipelineRunMetrics:
    """Create initial pipeline_run_metrics record."""
    from app.state_machines import PipelineRunEvent, transition_pipeline_run

    metrics = session.query(PipelineRunMetrics).filter(PipelineRunMetrics.run_id == run_id).first()
    if metrics is None:
        metrics = PipelineRunMetrics(run_id=run_id, run_started_at=started_at)
        session.add(metrics)
    transition_pipeline_run(
        metrics,
        PipelineRunEvent.WORKER_START,
        now=started_at,
    )
    session.flush()
    return metrics


def update_run_metrics(
    session: Session,
    run_id: str,
    **kwargs,
) -> None:
    """Update pipeline_run_metrics with new values."""
    metrics = session.query(PipelineRunMetrics).filter(
        PipelineRunMetrics.run_id == run_id
    ).first()
    
    if metrics:
        for key, value in kwargs.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)
        session.flush()


def finalize_run_metrics(
    session: Session,
    run_id: str,
    status: str,
    quality_state: str = "ok",
    error_message: Optional[str] = None,
) -> None:
    """Finalize run metrics with completion status."""
    from app.state_machines import (
        PipelineRunEvent,
        PipelineRunStatus,
        transition_pipeline_run,
    )

    completed_at = datetime.now(timezone.utc)
    
    metrics = session.query(PipelineRunMetrics).filter(
        PipelineRunMetrics.run_id == run_id
    ).first()
    
    if metrics:
        event_by_status = {
            PipelineRunStatus.SKIPPED_LOCKED.value: PipelineRunEvent.SKIP_LOCKED,
            PipelineRunStatus.SUCCESS.value: PipelineRunEvent.COMPLETE_SUCCESS,
            PipelineRunStatus.DEGRADED.value: PipelineRunEvent.COMPLETE_DEGRADED,
            PipelineRunStatus.FAILED.value: PipelineRunEvent.COMPLETE_FAILED,
        }
        event = event_by_status.get(status, PipelineRunEvent.COMPLETE_FAILED)
        transition_pipeline_run(
            metrics,
            event,
            now=completed_at,
            error_message=error_message,
            quality_state_override=quality_state,
        )
        session.flush()


def evaluate_pipeline_result(result: dict, *, train_model: bool) -> tuple[dict, str, Optional[str]]:
    """Return critical failures, quality state, and user-visible status message."""
    critical_errors = {
        key: value
        for key, value in result.items()
        if key in {
            "news_raw_error",
            "news_processed_error",
            "cutoff_error",
            "price_error",
            "scoring_error",
            "aggregation_error",
            "snapshot_error",
        }
        and value
    }
    if train_model and (result.get("training_error") or not result.get("model_trained")):
        critical_errors["training_error"] = (
            result.get("training_error") or "training did not promote an artifact"
        )
    has_primary_snapshot = bool(
        result.get("tft_snapshot_generated") or result.get("snapshot_generated")
    )
    if not has_primary_snapshot:
        critical_errors["snapshot"] = (
            result.get("tft_persistence_error")
            or result.get("snapshot_degraded_reason")
            or "no primary forecast snapshot generated"
        )
    if train_model and result.get("promoted_artifact_version") != result.get("artifact_version"):
        critical_errors["artifact_version"] = (
            f"promoted={result.get('promoted_artifact_version')} "
            f"snapshot={result.get('artifact_version')}"
        )

    operational_fallbacks = int(result.get("operational_fallback_count") or 0)
    llm_successes = int(result.get("llm_success_count") or 0)
    if operational_fallbacks > 0 and llm_successes == 0:
        return critical_errors, "degraded", "All LLM-eligible articles used operational fallback"
    if result.get("commentary_generation_mode") == "deterministic_fallback":
        return critical_errors, "degraded", "Commentary used deterministic fallback"
    if result.get("tft_persistence_error") or result.get("tft_snapshot_degraded"):
        return critical_errors, "degraded", "TFT inference snapshot was not persisted as healthy"

    raw_inserted = int(result.get("news_raw_inserted") or 0)
    processed_inserted = int(result.get("news_processed_inserted") or 0)
    if raw_inserted == 0 and processed_inserted == 0:
        return critical_errors, "stale", "No new articles - sources may not have updated"
    if raw_inserted > 0 and processed_inserted == 0:
        return critical_errors, "ok", f"All {raw_inserted} articles were duplicates"
    return critical_errors, "ok", None


def _xgb_commentary_context(payloads: list[dict]) -> dict:
    """Commentary context taken from the newest XGBoost snapshot payload.

    The snapshot row keeps the whole report in ``report_json``; the ORM row has
    no ``sentiment_index`` / ``top_influencers`` columns, so the payload is the
    only place these values live. Payloads are expected newest first.
    """
    context = {
        "sentiment_index": 0.0,
        "sentiment_label": "Neutral",
        "top_influencers": [],
        "news_count": 0,
    }
    for payload in payloads or []:
        if not isinstance(payload, dict):
            continue
        if payload.get("model_type") == "TFT-ASRO":
            continue
        version = str(payload.get("artifact_version") or "")
        if not version.startswith("xgb-") and not payload.get("top_influencers"):
            continue
        data_quality = payload.get("data_quality")
        news_count = 0
        if isinstance(data_quality, dict):
            try:
                news_count = int(data_quality.get("news_count_7d") or 0)
            except (TypeError, ValueError):
                news_count = 0
        try:
            sentiment_index = float(payload.get("sentiment_index") or 0.0)
        except (TypeError, ValueError):
            sentiment_index = 0.0
        return {
            "sentiment_index": sentiment_index,
            "sentiment_label": payload.get("sentiment_label") or "Neutral",
            "top_influencers": payload.get("top_influencers") or [],
            "news_count": news_count,
        }
    return context


def prepare_commentary_report(
    report: Optional[dict],
    tft_status_note: Optional[str] = None,
) -> tuple[dict, Optional[str]]:
    """Keep usable model inputs when only freshness/news quality is degraded."""
    prepared = report or {}
    notes = [tft_status_note] if tft_status_note else []
    model_unusable = (
        prepared.get("model_state") in {"retrain_required", "offline"}
        or prepared.get("is_forecast_healthy") is False
    )
    if prepared.get("quality_state") == "degraded" and prepared.get("message"):
        notes.append(str(prepared["message"]))
    if model_unusable:
        notes.append("Primary forecast model is unavailable; commentary excludes its price signal.")
        prepared = {}
    return prepared, " ".join(dict.fromkeys(notes)) or None


# =============================================================================
# Main pipeline task
# =============================================================================

async def run_pipeline(
    ctx: dict,
    run_id: str,
    train_model: bool = False,
    trigger_source: str = "unknown",
    enqueued_at: str = None,
) -> dict:
    """
    Main pipeline task - executed by arq worker.
    
    This is the ONLY entrypoint for pipeline execution.
    
    Faz 2 Flow:
        Stage 1a: News ingestion → news_raw
        Stage 1b: Raw processing → news_processed
        Stage 1c: Cut-off calculation
        Stage 1d: Price ingestion
        Stage 2: Sentiment scoring
        Stage 3: Sentiment aggregation
        Stage 3.5: FinBERT embedding extraction
        Stage 4: XGBoost training (optional)
        Stage 5: XGBoost snapshot
        Stage 5.5: TFT-ASRO inference (downloads checkpoint from HF Hub)
        Stage 6: Commentary generation

    Note: TFT-ASRO full training is handled exclusively by the weekly
    tft-training.yml GitHub workflow. The daily pipeline only runs inference.

    Args:
        ctx: arq context (contains redis connection)
        run_id: Unique identifier for this run
        train_model: Whether to train the XGBoost model
        trigger_source: Where the trigger came from (cron, manual, api)
        enqueued_at: ISO timestamp when job was enqueued
        
    Returns:
        dict with run results
    """
    started_at = datetime.now(timezone.utc)
    holder_id = f"{socket.gethostname()}:{os.getpid()}"
    run_uuid = uuid.UUID(run_id) if isinstance(run_id, str) else run_id
    
    logger.info(f"[run_id={run_id}] Pipeline starting: trigger={trigger_source}, train_model={train_model}")
    
    # Initialize database (runs DDL/migrations once per engine instance)
    ensure_db_initialized()
    
    # Get a dedicated session for this pipeline run
    # IMPORTANT: This session holds the advisory lock
    session: Session = SessionLocal()
    lock_connection = _create_pipeline_lock_connection()
    lock_handle = lock_connection if lock_connection is not None else session
    quality_state = "ok"
    result = {}
    
    try:
        # 0. Create run metrics record
        create_run_metrics(session, run_id, started_at)
        update_run_metrics(
            session,
            run_id,
            trigger_source=trigger_source,
            train_model_requested=train_model,
            enqueued_at=(datetime.fromisoformat(enqueued_at) if enqueued_at else None),
        )
        session.commit()
        
        # 1. Acquire distributed lock
        if not try_acquire_lock(lock_handle, PIPELINE_LOCK_KEY):
            logger.warning(f"[run_id={run_id}] Pipeline skipped: lock held by another process")
            finalize_run_metrics(session, run_id, status="skipped_locked", quality_state="skipped")
            session.commit()
            return {
                "run_id": run_id,
                "status": "skipped_locked",
                "message": "Another pipeline is running",
            }
        
        # Write lock visibility (best-effort)
        write_lock_visibility(session, PIPELINE_LOCK_KEY, run_id, holder_id)
        session.commit()
        
        logger.info(f"[run_id={run_id}] Lock acquired, executing pipeline...")
        
        # 2. Execute pipeline stages with proper commit boundaries
        result = await _execute_pipeline_stages_v2(
            session=session,
            run_id=run_id,
            run_uuid=run_uuid,
            train_model=train_model,
        )

        critical_errors, quality_state, quality_message = evaluate_pipeline_result(
            result,
            train_model=train_model,
        )
        update_run_metrics(session, run_id, stage_results_json=json.dumps(result, default=str, ensure_ascii=True))
        session.commit()
        if critical_errors:
            raise RuntimeError(f"Critical pipeline stages failed: {json.dumps(critical_errors, default=str)}")
        if quality_message:
            result["message"] = quality_message
        
        # 3. Record success
        finished_at = datetime.now(timezone.utc)
        duration = (finished_at - started_at).total_seconds()
        
        finalize_run_metrics(
            session, run_id, 
            status="degraded" if quality_state == "degraded" else "success",
            quality_state=quality_state,
        )
        session.commit()
        
        logger.info(f"[run_id={run_id}] Pipeline completed in {duration:.1f}s")
        
        return {
            "run_id": run_id,
            "status": "degraded" if quality_state == "degraded" else "success",
            "quality_state": quality_state,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_seconds": duration,
            "train_model": train_model,
            **result,
        }
        
    except asyncio.CancelledError:
        # arq cancels a job when job_timeout is reached. CancelledError is a
        # BaseException, so the regular failure handler below does not catch
        # it; without this branch the finally block releases the advisory lock
        # while leaving pipeline_run_metrics.status stuck at "running".
        logger.error(
            "[run_id=%s] Pipeline worker task was cancelled (likely job timeout)",
            run_id,
        )
        try:
            finalize_run_metrics(
                session,
                run_id,
                status="failed",
                quality_state="failed",
                error_message="worker_cancelled_or_timed_out",
            )
            session.commit()
        except Exception:
            session.rollback()
        raise
    except Exception as e:
        logger.error(f"[run_id={run_id}] Pipeline failed: {e}", exc_info=True)
        
        try:
            finalize_run_metrics(
                session, run_id,
                status="failed",
                quality_state="failed",
                error_message=str(e)[:1000],
            )
            session.commit()
        except Exception:
            session.rollback()
        
        raise
        
    finally:
        # Always release lock and cleanup
        try:
            release_lock(lock_handle, PIPELINE_LOCK_KEY)
            clear_lock_visibility(session, PIPELINE_LOCK_KEY)
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()
            if lock_connection is not None:
                lock_connection.close()


def _persist_tft_report_snapshot(session, tft_report: dict, run_id=None):
    """Persist the (already enriched) TFT report as the latest snapshot row.

    Moves the per-forecast ``explain`` payload out of ``tft_report`` and stores
    it as ``explain_json`` (stamping it with the ``run_id`` so the stored
    explanation is traceable to the run that produced it).

    Fail-open contract: if persisting with ``explain_json`` fails, the failed
    flush is rolled back and the snapshot write is retried once with
    ``explain_json=None`` so an optional explanation failure can never drop the
    forecast snapshot.

    Returns ``(explain_payload, persisted, error)`` where ``persisted`` is
    False on a write failure and ``error`` carries its message. Persistence
    failures never fail the pipeline stage.
    """
    explain_payload = tft_report.pop("explain", None)
    if isinstance(explain_payload, dict):
        explain_payload["run_id"] = str(run_id) if run_id is not None else None
    elif explain_payload is not None:
        logger.warning(
            f"[run_id={run_id}] Dropping non-dict TFT explain payload of type "
            f"{type(explain_payload).__name__}"
        )
        explain_payload = None

    prediction = tft_report.get("prediction") or {}
    reference_price_date = prediction.get("reference_price_date")
    normalized_run_id = str(run_id) if run_id is not None else None

    def _write_row(explain_value):
        from app.models import TFTPredictionSnapshot

        snapshot_row = TFTPredictionSnapshot(
            symbol="HG=F",
            payload_json=tft_report,
            generated_at=datetime.now(timezone.utc),
            reference_price_date=reference_price_date,
            run_id=normalized_run_id,
            explain_json=explain_value,
        )
        session.add(snapshot_row)
        session.flush()

    try:
        _write_row(explain_payload)
        logger.info(
            f"[run_id={run_id}] TFT prediction persisted "
            f"(reference_price_date={reference_price_date}, "
            f"explain={'yes' if isinstance(explain_payload, dict) else 'no'})"
        )
        return explain_payload, True, None
    except Exception as persist_exc:
        session.rollback()
        if explain_payload is not None:
            logger.warning(
                f"[run_id={run_id}] Failed to persist TFT snapshot with explain_json "
                f"({persist_exc}); retrying with explain_json=None"
            )
            try:
                _write_row(None)
                logger.info(
                    f"[run_id={run_id}] TFT prediction persisted without explain_json "
                    f"after downgrade (reference_price_date={reference_price_date})"
                )
                return None, True, None
            except Exception as retry_exc:
                persist_exc = retry_exc
                session.rollback()

        logger.error(
            f"[run_id={run_id}] Failed to persist TFT snapshot: "
            f"{persist_exc}",
            exc_info=True,
        )
        return explain_payload, False, str(persist_exc)


async def _execute_pipeline_stages_v2(
    session: Session,
    run_id: str,
    run_uuid: uuid.UUID,
    train_model: bool,
) -> dict:
    """
    Execute pipeline stages with Faz 2 news pipeline integration.
    
    Each stage has proper commit boundaries and metrics updates.
    """
    from app.settings import get_settings
    
    settings = get_settings()
    result = {}
    
    # -------------------------------------------------------------------------
    # Stage 1a: News ingestion → news_raw (FAZ 2)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 1a: News ingestion → news_raw")
    try:
        from pipelines.ingestion.news import ingest_news_to_raw
        
        raw_stats = ingest_news_to_raw(
            session=session,
            run_id=run_uuid,
        )
        session.commit()
        
        result["news_raw_inserted"] = raw_stats.get("inserted", 0)
        result["news_raw_duplicates"] = raw_stats.get("duplicates", 0)
        
        update_run_metrics(
            session, run_id,
            news_raw_inserted=raw_stats.get("inserted", 0),
            news_raw_duplicates=raw_stats.get("duplicates", 0),
        )
        session.commit()
        
        logger.info(f"[run_id={run_id}] news_raw: {raw_stats.get('inserted', 0)} inserted")
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 1a failed: {e}")
        result["news_raw_error"] = str(e)
        session.rollback()
    
    # -------------------------------------------------------------------------
    # Stage 1b: Raw → Processed (FAZ 2)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 1b: news_raw → news_processed")
    try:
        from pipelines.processing.news import process_raw_to_processed
        
        proc_stats = process_raw_to_processed(
            session=session,
            run_id=run_uuid,
            batch_size=200,
        )
        session.commit()
        
        result["news_processed_inserted"] = proc_stats.get("inserted", 0)
        result["news_processed_duplicates"] = proc_stats.get("duplicates", 0)
        
        update_run_metrics(
            session, run_id,
            news_processed_inserted=proc_stats.get("inserted", 0),
            news_processed_duplicates=proc_stats.get("duplicates", 0),
        )
        session.commit()
        
        logger.info(f"[run_id={run_id}] news_processed: {proc_stats.get('inserted', 0)} inserted")
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 1b failed: {e}")
        result["news_processed_error"] = str(e)
        session.rollback()
    
    # -------------------------------------------------------------------------
    # Stage 1c: Cut-off calculation (FAZ 2)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 1c: Computing news cut-off")
    try:
        from pipelines.cutoff import compute_news_cutoff
        
        cutoff_dt = compute_news_cutoff(
            run_datetime=datetime.now(timezone.utc),
            market_tz=settings.market_timezone,
            market_close=settings.market_close_time,
            buffer_minutes=settings.cutoff_buffer_minutes,
        )
        
        result["news_cutoff_time"] = cutoff_dt.isoformat()
        
        update_run_metrics(session, run_id, news_cutoff_time=cutoff_dt)
        session.commit()
        
        logger.info(f"[run_id={run_id}] Cut-off: {cutoff_dt.isoformat()}")
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 1c failed: {e}")
        result["cutoff_error"] = str(e)
    
    # -------------------------------------------------------------------------
    # Stage 1d: Price ingestion (existing)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 1d: Price ingestion")
    try:
        from app.data_manager import ingest_prices
        
        price_stats = ingest_prices(session)
        session.commit()
        
        result["symbols_fetched"] = len(price_stats)
        result["price_bars_updated"] = sum(
            s.get("imported", 0) for s in price_stats.values()
        )
        
        update_run_metrics(
            session, run_id,
            price_bars_updated=result["price_bars_updated"],
        )
        session.commit()
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 1d failed: {e}")
        result["price_error"] = str(e)
        session.rollback()
    
    # -------------------------------------------------------------------------
    # Stage 2: Sentiment scoring (V2 - news_processed based)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 2: Sentiment scoring")
    try:
        from app.ai_engine import score_unscored_processed_articles

        scoring_stats = score_unscored_processed_articles(session)
        session.commit()

        result["articles_scored"] = int(scoring_stats.get("scored_count", 0))
        result["articles_scored_v2"] = int(scoring_stats.get("scored_count", 0))
        result["llm_parse_fail_count"] = int(scoring_stats.get("parse_fail_count", 0))
        result["escalation_count"] = int(scoring_stats.get("escalation_count", 0))
        result["fallback_count"] = int(scoring_stats.get("fallback_count", 0))
        result["llm_success_count"] = int(scoring_stats.get("llm_success_count", 0))
        result["operational_fallback_count"] = int(scoring_stats.get("operational_fallback_count", 0))
        result["policy_fallback_count"] = int(scoring_stats.get("policy_fallback_count", 0))

        update_run_metrics(
            session,
            run_id,
            articles_scored_v2=result["articles_scored_v2"],
            llm_parse_fail_count=result["llm_parse_fail_count"],
            escalation_count=result["escalation_count"],
            fallback_count=result["fallback_count"],
            llm_success_count=result["llm_success_count"],
            operational_fallback_count=result["operational_fallback_count"],
            policy_fallback_count=result["policy_fallback_count"],
        )
        session.commit()
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 2 failed: {e}")
        result["scoring_error"] = str(e)
        session.rollback()

    # -------------------------------------------------------------------------
    # Stage 2.5: Batch Turkish news translation (fail-open, snapshot-only UI)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 2.5: Batch news TR translation")
    try:
        from app.news_translation import translate_untranslated_recent_news

        news_tr_stats = await translate_untranslated_recent_news(session)
        result["news_translated_tr"] = int(news_tr_stats.get("translated_count", 0))
        result["news_translation_batches"] = int(news_tr_stats.get("batches_succeeded", 0))
        result["news_translation_provider"] = news_tr_stats.get("provider_used")
        if news_tr_stats.get("skipped_reason"):
            result["news_translation_skipped_reason"] = news_tr_stats.get("skipped_reason")
        logger.info(
            f"[run_id={run_id}] news TR translation: "
            f"{result['news_translated_tr']}/{news_tr_stats.get('candidate_count', 0)} translated "
            f"via {result['news_translation_provider'] or news_tr_stats.get('skipped_reason') or 'none'}"
        )
    except Exception as e:
        logger.warning(f"[run_id={run_id}] Stage 2.5 (news TR translation) failed (fail-open): {e}")
        result["news_translation_error"] = str(e)
        session.rollback()

    # -------------------------------------------------------------------------
    # Stage 3: Sentiment aggregation (existing)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 3: Sentiment aggregation")
    try:
        from app.ai_engine import aggregate_daily_sentiment_v2

        days_aggregated_v2 = aggregate_daily_sentiment_v2(session)
        session.commit()
        
        result["days_aggregated_v2"] = days_aggregated_v2
        
    except Exception as e:
        logger.error(f"[run_id={run_id}] Stage 3 failed: {e}")
        result["aggregation_error"] = str(e)
        session.rollback()
    
    # -------------------------------------------------------------------------
    # Stage 3.5: FinBERT embedding extraction (TFT-ASRO)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 3.5: FinBERT embedding extraction")
    try:
        from pathlib import Path
        from deep_learning.config import get_tft_config

        tft_cfg = get_tft_config()
        if not bool(getattr(tft_cfg.feature_store, "include_news_features", False)):
            logger.info(
                f"[run_id={run_id}] Stage 3.5 skipped: FinBERT embeddings decoupled from TFT "
                "(include_news_features=False)"
            )
            result["tft_embeddings_computed"] = 0
            result["tft_embeddings_skipped"] = 0
            result["tft_embeddings_skipped_reason"] = "news_features_decoupled_from_tft"
            result["tft_pca_fitted"] = False
            result["tft_pca_deferred"] = False
        else:
            from deep_learning.data.embeddings import backfill_embeddings

            pca_path = Path(tft_cfg.embedding.pca_model_path)
            tft_dir = Path(tft_cfg.training.best_model_path).parent
            try:
                from deep_learning.models.hub import sync_tft_artifacts_if_stale

                if not pca_path.exists():
                    logger.info(
                        f"[run_id={run_id}] PCA artifact missing at {pca_path} before Stage 3.5 - "
                        "synchronizing HF Hub artifacts"
                    )
                sync_tft_artifacts_if_stale(
                    local_dir=tft_dir,
                    repo_id=tft_cfg.training.hf_model_repo,
                )
            except Exception as hub_exc:
                logger.debug(
                    f"[run_id={run_id}] Pre-Stage 3.5 HF Hub sync skipped/failed: {hub_exc}"
                )

            emb_stats = backfill_embeddings(
                days=settings.tft_embedding_backfill_days,
                pca_dim=tft_cfg.embedding.pca_dim,
                batch_size=settings.tft_embedding_batch_size,
            )
            session.commit()

            result["tft_embeddings_computed"] = emb_stats.get("embedded", 0)
            result["tft_embeddings_skipped"] = emb_stats.get("skipped", 0)
            result["tft_pca_fitted"] = emb_stats.get("pca_fitted", False)
            result["tft_pca_deferred"] = emb_stats.get("pca_deferred", False)

            update_run_metrics(
                session, run_id,
                tft_embeddings_computed=emb_stats.get("embedded", 0),
            )
            session.commit()

            logger.info(
                f"[run_id={run_id}] FinBERT embeddings: "
                f"{emb_stats.get('embedded', 0)} computed, {emb_stats.get('skipped', 0)} skipped"
            )
            if emb_stats.get("pca_deferred"):
                logger.info(
                    f"[run_id={run_id}] FinBERT PCA deferred: "
                    "insufficient samples for the configured component count"
                )

    except ImportError:
        logger.info(f"[run_id={run_id}] Stage 3.5 skipped: deep_learning module not available")
    except Exception as e:
        logger.warning(f"[run_id={run_id}] Stage 3.5 failed (non-critical): {e}")
        result["tft_embedding_error"] = str(e)
        session.rollback()

    # -------------------------------------------------------------------------
    # Stage 4: Model training (optional)
    # -------------------------------------------------------------------------
    if train_model:
        logger.info(f"[run_id={run_id}] Stage 4: Model training")
        try:
            from app.ai_engine import train_xgboost_model
            
            train_result = train_xgboost_model(session)
            if not train_result:
                raise RuntimeError("XGBoost training returned no result")
            
            result["model_trained"] = True
            result["model_metrics"] = train_result.get("metrics", {})
            result["promoted_artifact_version"] = train_result.get("artifact_version")
            
            update_run_metrics(
                session, run_id,
                train_mae=train_result.get("metrics", {}).get("train_mae"),
                val_mae=train_result.get("metrics", {}).get("val_mae"),
                promoted_artifact_version=result["promoted_artifact_version"],
            )
            session.commit()
            
        except Exception as e:
            logger.error(f"[run_id={run_id}] Stage 4 failed: {e}")
            result["training_error"] = str(e)
            result["model_trained"] = False
            session.rollback()
    else:
        result["model_trained"] = False

    # -------------------------------------------------------------------------
    # Stage 4.5: TFT-ASRO — inference only (training handled by weekly
    # tft-training.yml workflow; daily pipeline never retrains TFT)
    # -------------------------------------------------------------------------
    result["tft_trained"] = False

    # -------------------------------------------------------------------------
    # Stage 5: Legacy XGBoost snapshot (retired from routine runs; only when train_model=True)
    # -------------------------------------------------------------------------
    snapshot_report = None  # Will be set by Stage 5.5 (5D Primary) or legacy Stage 5
    tft_commentary_note = None
    # XAI context forwarded to Stage 6 commentary (both stay None unless the
    # Stage 5.5 snapshot was healthy, persisted, and carried an explanation).
    tft_explain_payload = None
    tft_commentary_summary = None
    if train_model:
        logger.info(f"[run_id={run_id}] Stage 5: Generate legacy XGBoost snapshot (explicit train_model=True)")
        try:
            from app.inference import generate_analysis_report, save_analysis_snapshot

            report = generate_analysis_report(session, "HG=F")

            if report:
                report["quality_state"] = "ok"
                if result.get("news_processed_inserted", 0) == 0:
                    report["quality_state"] = "degraded"
                    report["message"] = "No fresh news data"

                save_analysis_snapshot(session, report, "HG=F")
                session.commit()

                result["snapshot_generated"] = True
                result["artifact_version"] = report.get("artifact_version")
                snapshot_report = report
                update_run_metrics(
                    session,
                    run_id,
                    snapshot_generated=True,
                    artifact_version=result["artifact_version"],
                )
                session.commit()
            else:
                result["snapshot_generated"] = False
                result["snapshot_degraded_reason"] = "legacy_xgb_unavailable_or_metadata_incomplete"
                logger.warning(
                    f"[run_id={run_id}] XGBoost snapshot unavailable or metadata incomplete; "
                    "continuing with 5D primary pipeline"
                )

        except Exception as e:
            logger.error(f"[run_id={run_id}] Stage 5 failed: {e}")
            result["snapshot_error"] = str(e)
            result["snapshot_generated"] = False
            session.rollback()
    else:
        logger.info(f"[run_id={run_id}] Stage 5 skipped: legacy XGBoost snapshot retired in 5D-primary mode")
        result["snapshot_generated"] = False
        result["snapshot_skipped_reason"] = "xgb_retired_5d_primary"
    
    # -------------------------------------------------------------------------
    # Stage 5.5: TFT-ASRO snapshot (parallel to XGBoost snapshot)
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 5.5: TFT-ASRO snapshot")
    try:
        from deep_learning.inference.predictor import generate_tft_analysis
        from deep_learning.config import get_tft_config
        from pathlib import Path

        tft_cfg = get_tft_config()
        ckpt = Path(tft_cfg.training.best_model_path)
        tft_dir = ckpt.parent

        artifact_set_valid = False
        try:
            from deep_learning.models.hub import sync_tft_artifacts_if_stale, validate_tft_artifact_set

            artifact_set_valid = sync_tft_artifacts_if_stale(
                local_dir=tft_dir,
                repo_id=tft_cfg.training.hf_model_repo,
            )
            if not artifact_set_valid:
                artifact_set_valid = validate_tft_artifact_set(tft_dir)
        except Exception as hub_exc:
            logger.warning(f"[run_id={run_id}] HF Hub artifact sync before inference failed: {hub_exc}")
            try:
                from deep_learning.models.hub import validate_tft_artifact_set

                artifact_set_valid = validate_tft_artifact_set(tft_dir)
            except Exception:
                artifact_set_valid = False

        if ckpt.exists() and artifact_set_valid:
            tft_report = generate_tft_analysis(session, "HG=F", include_explain=True)

            if "error" not in tft_report:
                try:
                    from deep_learning.contract import RETURN_SPACE

                    prediction = tft_report.get("prediction") or {}
                    is_forecast_healthy = bool(tft_report.get("is_forecast_healthy", True))
                    tft_report["return_space"] = RETURN_SPACE
                    tft_report["is_forecast_healthy"] = is_forecast_healthy
                    tft_report["primary_horizon"] = tft_report.get(
                        "primary_horizon",
                        "5D" if is_forecast_healthy else None,
                    )
                    tft_report["primary_forecast_return"] = tft_report.get(
                        "primary_forecast_return",
                        prediction.get("weekly_return") if is_forecast_healthy else None,
                    )
                    tft_report["primary_forecast_q10"] = tft_report.get(
                        "primary_forecast_q10",
                        prediction.get("weekly_return_q10_calibrated") if is_forecast_healthy else None,
                    )
                    tft_report["primary_forecast_q90"] = tft_report.get(
                        "primary_forecast_q90",
                        prediction.get("weekly_return_q90_calibrated") if is_forecast_healthy else None,
                    )
                    tft_report["t1_impulse"] = tft_report.get("t1_impulse")
                    tft_report["t1_return"] = tft_report.get(
                        "t1_return",
                        prediction.get("predicted_return_median") if is_forecast_healthy else None,
                    )
                except Exception as contract_exc:
                    result["tft_contract_error"] = str(contract_exc)
                    logger.warning(
                        "[run_id=%s] TFT response contract enrichment failed: %s",
                        run_id,
                        contract_exc,
                    )
                # Persist the full report so /api/analysis/tft/{symbol}
                # can serve it without re-running inference. This is the
                # canonical source the frontend reads from.
                explain_payload, persisted, persist_error = _persist_tft_report_snapshot(
                    session, tft_report, run_id
                )
                if persist_error is not None:
                    result["tft_persistence_error"] = persist_error

                result["tft_explain_generated"] = bool(persisted and isinstance(explain_payload, dict))
                is_forecast_healthy = bool(tft_report.get("is_forecast_healthy", True))
                result["tft_snapshot_generated"] = bool(is_forecast_healthy and persisted)
                if is_forecast_healthy and persisted:
                    if isinstance(explain_payload, dict):
                        tft_explain_payload = explain_payload
                    prediction_block = tft_report.get("prediction")
                    tft_commentary_summary = {
                        "primary_forecast_return": tft_report.get("primary_forecast_return"),
                        "primary_forecast_q10": tft_report.get("primary_forecast_q10"),
                        "primary_forecast_q90": tft_report.get("primary_forecast_q90"),
                        "direction": tft_report.get("direction"),
                        "signal_state": tft_report.get("signal_state"),
                        "has_directional_edge": tft_report.get("has_directional_edge"),
                        "neutral_band_pct": tft_report.get("neutral_band_pct"),
                        "cone_skew_ratio": tft_report.get("cone_skew_ratio"),
                        "cone_skew_label": tft_report.get("cone_skew_label"),
                        "risk_level": tft_report.get("risk_level"),
                        "reference_price_date": (
                            prediction_block.get("reference_price_date")
                            if isinstance(prediction_block, dict)
                            else None
                        ),
                        "is_stale": bool(tft_report.get("is_stale", False)),
                        "baseline_staleness_days": tft_report.get("baseline_staleness_days", 0),
                        "volatility_stress": tft_report.get("volatility_stress"),
                        "tactical_5d": tft_report.get("tactical_5d"),
                        "model_diagnostics": (
                            tft_report.get("model_diagnostics")
                            or (
                                prediction_block.get("model_diagnostics")
                                if isinstance(prediction_block, dict)
                                else None
                            )
                        ),
                    }
                    update_run_metrics(session, run_id, tft_snapshot_generated=True)
                    session.commit()
                    logger.info(f"[run_id={run_id}] TFT-ASRO snapshot generated")
                elif persisted:
                    result["tft_snapshot_degraded"] = True
                    tft_commentary_note = (
                        "TFT weekly model unavailable due to incompatible checkpoint metadata; "
                        "commentary excludes TFT signal."
                    )
                    update_run_metrics(session, run_id, tft_snapshot_generated=False)
                    session.commit()
                    logger.warning(
                        f"[run_id={run_id}] TFT degraded snapshot persisted: "
                        f"{tft_report.get('model_state', 'degraded')}"
                    )

                # Promote healthy 5D primary report directly as the commentary baseline.
                if is_forecast_healthy and persisted:
                    snapshot_report = tft_report
            else:
                result["tft_snapshot_generated"] = False
                result["tft_snapshot_degraded"] = True
                result["tft_persistence_error"] = str(tft_report.get("error") or "tft_prediction_error")
                logger.warning(f"[run_id={run_id}] TFT prediction error: {tft_report.get('error')}")
        elif ckpt.exists():
            result["tft_snapshot_generated"] = False
            result["tft_snapshot_degraded"] = True
            result["tft_persistence_error"] = "invalid_tft_artifact_set"
            logger.warning(f"[run_id={run_id}] Stage 5.5 aborted inference: TFT artifact set validation failed")
        else:
            result["tft_snapshot_generated"] = False
            logger.info(f"[run_id={run_id}] Stage 5.5 skipped: no TFT checkpoint found (train-tft workflow has not run yet)")

    except ImportError:
        result["tft_snapshot_generated"] = False
    except Exception as e:
        logger.warning(f"[run_id={run_id}] Stage 5.5 failed (non-critical): {e}")
        result["tft_snapshot_generated"] = False
        result["tft_snapshot_degraded"] = True
        result["tft_persistence_error"] = str(e)
        session.rollback()

    # -------------------------------------------------------------------------
    # Stage 5.7: Long-Term Outlook snapshot (20D / 60D) — fail-open
    # -------------------------------------------------------------------------
    logger.info(f"[run_id={run_id}] Stage 5.7: Long-Term Outlook snapshot")
    try:
        from long_term.service import run_long_term_outlook_stage

        lt_res = run_long_term_outlook_stage(session, symbol="HG=F", run_id=run_id)
        result["long_term_outlook"] = lt_res
        result["long_term_snapshot_generated"] = bool(
            isinstance(lt_res, dict) and lt_res.get("ok") and lt_res.get("generated")
        )
    except ImportError:
        result["long_term_snapshot_generated"] = False
    except Exception as lt_exc:
        logger.warning(f"[run_id={run_id}] Stage 5.7 failed (non-critical): {lt_exc}")
        result["long_term_snapshot_generated"] = False
        session.rollback()

    # -------------------------------------------------------------------------
    # Stage 6: Generate commentary (if any snapshot was generated)
    # -------------------------------------------------------------------------
    has_xgb_snapshot = result.get("snapshot_generated") and snapshot_report
    has_tft_snapshot = result.get("tft_snapshot_generated")

    if has_xgb_snapshot or has_tft_snapshot:
        logger.info(f"[run_id={run_id}] Stage 6: Generate commentary")
        try:
            from app.commentary import generate_and_save_commentary

            report, model_status_note = prepare_commentary_report(
                snapshot_report,
                tft_commentary_note,
            )
            if not report:
                logger.warning(
                    f"[run_id={run_id}] Excluding unusable forecast payload from commentary inputs"
                )
            
            # Default XGBoost Variable Extraction
            current_price = report.get("current_price")
            baseline_price = report.get("baseline_price")
            baseline_price_date = report.get("baseline_price_date")
            price_basis = report.get("price_basis")
            predicted_price = report.get("predicted_price")
            predicted_return = report.get("predicted_return", 0.0)
            sentiment_index = report.get("sentiment_index", 0.0)
            sentiment_label = report.get("sentiment_label", "Neutral")
            top_influencers = report.get("top_influencers", [])
            news_count = report.get("data_quality", {}).get("news_count_7d", 0)

            # --- 5D Primary Scheme (Chronos-2 + TFT-ASRO + native 7D news sentiment) ---
            is_tft = report.get("model_type") == "TFT-ASRO"
            if is_tft:
                prediction = report.get("prediction") if isinstance(report.get("prediction"), dict) else {}
                baseline_price = prediction.get("reference_price")
                baseline_price_date = prediction.get("reference_price_date")
                price_basis = (
                    "5-day cumulative return"
                    if report.get("primary_horizon") == "5D"
                    else prediction.get("return_basis")
                )
                predicted_price = prediction.get("weekly_price")
                if predicted_price is None:
                    predicted_price = prediction.get("predicted_price_median")
                predicted_return = report.get("primary_forecast_return")
                if predicted_return is None:
                    predicted_return = prediction.get("weekly_return")
                if predicted_return is None:
                    predicted_return = prediction.get("predicted_return_median", 0.0)
                top_influencers = []

                try:
                    from app.inference import (
                        get_current_price,
                        get_current_sentiment,
                        get_data_quality_stats,
                        get_sentiment_label,
                    )

                    # Guarantee current price isn't zero
                    fetched_price = get_current_price(session, "HG=F")
                    if fetched_price:
                        current_price = fetched_price

                    raw_sentiment = get_current_sentiment(session)
                    sentiment_index = float(raw_sentiment) if raw_sentiment is not None else 0.0
                    sentiment_label = get_sentiment_label(sentiment_index)
                    dq = get_data_quality_stats(session, "HG=F", days=7)
                    news_count = int((dq or {}).get("news_count_7d") or 0)
                except Exception as fallback_exc:
                    logger.warning(f"Error mapping 5D commentary context in Stage 6: {fallback_exc}")
            # --------------------------------

            # --- None-safety guard: f-string formatters crash on None ---
            current_price = float(current_price) if current_price is not None else None
            baseline_price = float(baseline_price) if baseline_price is not None else None
            predicted_price = float(predicted_price) if predicted_price is not None else None
            predicted_return = float(predicted_return or 0.0)
            sentiment_index = float(sentiment_index or 0.0)
            sentiment_label = sentiment_label or "Neutral"
            top_influencers = top_influencers or []
            news_count = int(news_count or 0)
            # -------------------------------------------------------------

            # --- Gather fail-open multi-horizon, catalyst & crowding context for Cuprum 2.0 ---
            long_term_summary: Optional[dict] = None
            try:
                from app.long_term_models import LongTermOutlookSnapshot

                lt_row = (
                    session.query(LongTermOutlookSnapshot)
                    .filter(LongTermOutlookSnapshot.symbol == "HG=F")
                    .order_by(LongTermOutlookSnapshot.generated_at.desc())
                    .first()
                )
                if lt_row is not None and isinstance(lt_row.payload_json, dict):
                    lt_payload = lt_row.payload_json
                    raw_horizons = lt_payload.get("horizons") or {}
                    compact_horizons: dict[str, dict] = {}
                    for hk in ("20D", "60D", "120D"):
                        h_obj = raw_horizons.get(hk)
                        if not isinstance(h_obj, dict):
                            continue
                        comp = h_obj.get("components") or {}
                        model_components: dict[str, float] = {}
                        for ck in (
                            "macro_ridge_return",
                            "theta_damped_return",
                            "lgbm_quantile_return",
                            "catboost_return",
                            "tabm_quantile_return",
                            "sign_magnitude_return",
                        ):
                            raw_cv = comp.get(ck)
                            if raw_cv is None or isinstance(raw_cv, bool):
                                continue
                            try:
                                fv = float(raw_cv)
                                if math.isfinite(fv):
                                    model_components[ck] = fv
                            except (TypeError, ValueError, OverflowError):
                                continue
                        drivers = [
                            d.get("label")
                            for d in (h_obj.get("key_drivers") or [])[:3]
                            if isinstance(d, dict) and d.get("label")
                        ]
                        compact_horizons[hk] = {
                            "stance": h_obj.get("stance"),
                            "signal_active": h_obj.get("signal_active"),
                            "valuation_regime": h_obj.get("valuation_regime"),
                            "expected_return": h_obj.get("expected_return"),
                            "scenario_mid_return": h_obj.get("scenario_mid_return"),
                            "scenario_target_return": h_obj.get("scenario_target_return"),
                            "conviction": h_obj.get("conviction"),
                            "conviction_label": h_obj.get("conviction_label"),
                            "core_asymmetry_ratio": h_obj.get("core_asymmetry_ratio"),
                            "asymmetry_ratio": h_obj.get("asymmetry_ratio"),
                            "invalidation_trigger": h_obj.get("invalidation_trigger"),
                            "consensus_agreement": comp.get("consensus_agreement"),
                            "model_components": model_components if model_components else None,
                            "top_drivers": drivers,
                        }
                    compact_scorecard: Optional[dict] = None
                    raw_sc = lt_payload.get("macro_scorecard")
                    if isinstance(raw_sc, dict):
                        raw_pillars = raw_sc.get("pillars")
                        pillar_items: list[tuple[str, dict]] = []
                        if isinstance(raw_pillars, dict):
                            pillar_items = [
                                (str(pk), pv)
                                for pk, pv in raw_pillars.items()
                                if isinstance(pv, dict)
                            ]
                        elif isinstance(raw_pillars, list):
                            pillar_items = [
                                (str(pv.get("key") or f"pillar_{idx}"), pv)
                                for idx, pv in enumerate(raw_pillars)
                                if isinstance(pv, dict)
                            ]
                        compact_pillars = [
                            {
                                "key": p_obj.get("key") or p_key,
                                "label": p_obj.get("label") or p_key,
                                "score_pct": p_obj.get("score_pct"),
                                "stance": p_obj.get("stance"),
                                "metrics": [
                                    {
                                        "name": m.get("name"),
                                        "formatted_value": m.get("formatted_value"),
                                        "signal": m.get("signal"),
                                    }
                                    for m in (p_obj.get("metrics") or [])[:3]
                                    if isinstance(m, dict) and m.get("name") and m.get("formatted_value")
                                ],
                            }
                            for p_key, p_obj in pillar_items
                        ]
                        if compact_pillars:
                            compact_scorecard = {
                                "composite_score": raw_sc.get("composite_score"),
                                "composite_stance": raw_sc.get("composite_stance"),
                                "pillars": compact_pillars,
                            }
                    if compact_horizons:
                        long_term_summary = {
                            "model_version": lt_row.model_version or lt_payload.get("model_version"),
                            "as_of_date": lt_row.as_of_date or lt_payload.get("as_of_date"),
                            "horizons": compact_horizons,
                            "macro_scorecard": compact_scorecard,
                        }
            except Exception as lt_ctx_exc:
                logger.debug(f"[run_id={run_id}] Stage 6 long-term context unavailable: {lt_ctx_exc}")

            catalyst_summary: Optional[dict] = None
            try:
                from app.catalyst_radar import build_catalyst_radar

                catalyst_summary = build_catalyst_radar(session)
            except Exception as cat_exc:
                logger.debug(f"[run_id={run_id}] Stage 6 catalyst radar unavailable: {cat_exc}")

            sentiment_context: Optional[dict] = None
            try:
                from app.models import DailySentimentV2

                v2_recent = (
                    session.query(DailySentimentV2)
                    .order_by(DailySentimentV2.date.desc())
                    .limit(6)
                    .all()
                )
                mom5 = None
                if len(v2_recent) >= 2 and v2_recent[0].sentiment_index is not None and v2_recent[-1].sentiment_index is not None:
                    mom5 = round(float(v2_recent[0].sentiment_index) - float(v2_recent[-1].sentiment_index), 4)
                crowding = (
                    "CROWDED_BULLISH"
                    if sentiment_index >= 0.30
                    else ("CROWDED_BEARISH" if sentiment_index <= -0.30 else "BALANCED")
                )
                sentiment_context = {
                    "crowding_regime": crowding,
                    "contrarian_caution": bool(abs(sentiment_index) >= 0.30),
                    "sentiment_momentum_5d": mom5,
                }
            except Exception as sent_ctx_exc:
                logger.debug(f"[run_id={run_id}] Stage 6 sentiment crowding unavailable: {sent_ctx_exc}")

            await generate_and_save_commentary(
                session=session,
                symbol="HG=F",
                current_price=current_price,
                baseline_price=baseline_price,
                baseline_price_date=baseline_price_date,
                price_basis=price_basis,
                predicted_price=predicted_price,
                predicted_return=predicted_return,
                sentiment_index=sentiment_index,
                sentiment_label=sentiment_label,
                top_influencers=top_influencers,
                news_count=news_count,
                model_status_note=model_status_note,
                tft_explain=tft_explain_payload,
                tft_summary=tft_commentary_summary,
                long_term_summary=long_term_summary,
                catalyst_summary=catalyst_summary,
                sentiment_context=sentiment_context,
            )
            session.commit()

            from app.models import AICommentary
            commentary_row = session.query(AICommentary).filter(AICommentary.symbol == "HG=F").first()
            result["commentary_generation_mode"] = (
                commentary_row.generation_mode if commentary_row is not None else "unknown"
            )
            result["commentary_fallback_reason"] = (
                commentary_row.fallback_reason if commentary_row is not None else None
            )

            result["commentary_generated"] = True
            update_run_metrics(
                session,
                run_id,
                commentary_generated=True,
                commentary_generation_mode=result["commentary_generation_mode"],
            )
            session.commit()

        except Exception as e:
            logger.warning(f"[run_id={run_id}] Stage 6 failed: {e}")
            result["commentary_generated"] = False
    else:
        logger.warning(f"[run_id={run_id}] Stage 6 skipped: no snapshot generated")
        result["commentary_generated"] = False
    
    return result


# =============================================================================
# arq worker lifecycle
# =============================================================================

async def startup(ctx: dict) -> None:
    """Called when worker starts."""
    logger.info("Worker starting up...")
    init_db()
    from app.state_machines import (
        PipelineRunEvent,
        PipelineRunStatus,
        transition_pipeline_run,
    )

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(
        minutes=get_settings().pipeline_orphan_timeout_minutes
    )
    with SessionLocal() as session:
        orphans = session.query(PipelineRunMetrics).filter(
            PipelineRunMetrics.status.in_((
                PipelineRunStatus.QUEUED.value,
                PipelineRunStatus.RUNNING.value,
            )),
            PipelineRunMetrics.run_started_at < cutoff,
        ).all()
        for orphan in orphans:
            transition_pipeline_run(
                orphan,
                PipelineRunEvent.EXPIRE_ORPHAN,
                now=now,
                error_message="worker_interrupted",
            )
        if orphans:
            session.commit()
            logger.warning("Closed %s orphaned pipeline run(s)", len(orphans))


async def shutdown(ctx: dict) -> None:
    """Called when worker shuts down."""
    logger.info("Worker shutting down...")
