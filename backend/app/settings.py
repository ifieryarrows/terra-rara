"""
Configuration management using pydantic-settings.
All settings are loaded from environment variables.
"""

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.instruments import TARGET_SYMBOL

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Database
    database_url: str = "sqlite:////data/app.db"
    
    # Pipeline lock & model storage
    pipeline_lock_file: str = "/data/pipeline.lock"
    model_dir: str = "/data/models"
    
    # News sources
    newsapi_key: Optional[str] = None
    fred_api_key: Optional[str] = None
    news_query: str = "copper OR copper price OR copper futures OR copper mining"
    news_language: str = "en"
    
    # Symbol set configuration
    symbol_set: str = "active"  # active | champion | challenger
    
    # Price data (yfinance) - Dashboard symbols (backward compatible)
    yfinance_symbols: str = "HG=F,DX-Y.NYB,CL=F,FXI,COPX,COPJ,BHP,FCX,SCCO,RIO,TECK,LUN.TO,IVN.TO,2899.HK"
    lookback_days: int = 1825  # 5 years to match TFT macro/cycle training window
    
    # Fuzzy deduplication
    fuzzy_dedup_threshold: int = 85
    fuzzy_dedup_window_hours: int = 48
    
    # Sentiment aggregation
    sentiment_tau_hours: float = 12.0
    sentiment_missing_fill: float = 0.0
    sentiment_non_neutral_boost: float = 1.35
    sentiment_soft_neutral_polarity_threshold: float = 0.12
    sentiment_soft_neutral_max_mag: float = 0.25
    sentiment_soft_neutral_scale: float = 0.8
    sentiment_relevance_min: float = 0.35
    sentiment_escalate_conflict_threshold: float = 0.55
    sentiment_horizon_days: int = 5
    sentiment_chunk_size: int = 6
    scoring_source: str = "news_processed"
    
    # API settings
    analysis_ttl_minutes: int = 30
    log_level: str = "INFO"
    environment: str = "development"
    cors_allowed_origins: str = (
        "http://localhost:3000,"
        "http://localhost:5173,"
        "http://127.0.0.1:3000,"
        "http://127.0.0.1:5173"
    )
    
    # NOTE: `futures_spot_adjustment` was removed 2026-04.
    # It was an unused 1:1 scaling constant between HG=F and XCU/USD which
    # encouraged the kind of implicit instrument mixing the pipeline now
    # explicitly rejects (see `get_current_price` in app/inference.py).
    # If a proper basis model is needed in the future, add it as a dedicated
    # module with rolling logic, not as a magic multiplier here.

    # Scheduler (DEPRECATED in API - external scheduler only)
    # These are kept for backward compatibility but scheduler no longer runs in API
    schedule_time: str = "03:10"
    tz: str = "Europe/Istanbul"
    scheduler_enabled: bool = False  # Default to False - scheduler is external now
    
    # Redis Queue (for worker)
    redis_url: str = "redis://localhost:6379/0"
    
    # IFM AI (Institute of Foundation Models - K2 Horizon)
    ifm_api_key: Optional[str] = None
    ifm_model: str = "IFM/K2-Horizon-375B-A23B"
    ifm_base_url: str = "https://api.ifm.ai/v1"
    ifm_timeout_seconds: float = 75.0
    ifm_reasoning_effort: str = "low"

    # Google Gemini API (direct free-tier Turkish translation pass)
    gemini_api_key: Optional[str] = None
    gemini_translation_model: str = "gemini-3-flash-preview"
    gemini_translation_fallback_model: Optional[str] = "gemini-3.5-flash-lite"
    # High-throughput batch news translation stays on Flash-Lite so daily
    # Desk Synthesis / Cuprum commentary keeps the full Flash preview quota.
    gemini_news_translation_model: str = "gemini-3.5-flash-lite"
    gemini_news_translation_fallback_models: str = "gemini-3.1-flash-lite,gemini-3-flash-preview"
    news_translation_enabled: bool = True
    news_translation_batch_size: int = 20
    news_translation_max_articles_per_run: int = 120
    news_translation_lookback_days: int = 7
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_timeout_seconds: float = 35.0

    # OpenRouter AI Commentary
    openrouter_api_key: Optional[str] = None
    # Rotated to when the primary key receives a rate-limit response.
    openrouter_api_key_backup: Optional[str] = None
    # Deprecated generic fallback. Keep it on a currently listed model that
    # supports the project's structured-output contract.
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    # Keep routine scoring lean; reserve the larger Super VL model for the
    # once-per-run commentary task and use a small tested model for escalation.
    openrouter_model_scoring: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_model_scoring_fast: Optional[str] = "nvidia/nemotron-3.5-lightning:free"
    openrouter_model_scoring_reliable: Optional[str] = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_model_commentary: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_model_translation: Optional[str] = "google/gemma-4-31b-it:free"
    openrouter_translation_fallback_models: Optional[str] = (
        "google/gemma-4-26b-a4b-it:free,"
        "z-ai/glm-5.3:free,"
        "nvidia/nemotron-3.5-super-vl:free"
    )
    # Stay below OpenRouter's free-model per-minute ceiling. The account-wide
    # daily allowance is separate, and bounded fallbacks can still consume it.
    openrouter_rpm: int = 12
    openrouter_max_retries: int = 1
    openrouter_timeout_seconds: float = 45.0
    openrouter_chain_deadline_seconds: float = 120.0
    # OpenRouter's free-model daily allowance is account-wide, not per model.
    # Failed attempts and model fallbacks can also consume that allowance.
    max_llm_articles_per_run: int = 100
    # Comma-separated list of additional OpenRouter model slugs used by the
    # client as transport-level fallbacks when the primary model 429s/5xx's.
    # Example: "google/gemini-flash-1.5:free,meta-llama/llama-3.1-8b-instruct:free"
    openrouter_fallback_models: Optional[str] = "nvidia/nemotron-3.5-super-vl:free"

    @property
    def gemini_news_translation_models_list(self) -> list[str]:
        """Ordered, deduplicated Gemini model chain for batch news translation."""
        models: list[str] = []
        primary = str(self.gemini_news_translation_model or "").strip()
        if primary:
            models.append(primary)
        raw_fallbacks = str(self.gemini_news_translation_fallback_models or "")
        for part in raw_fallbacks.split(","):
            candidate = part.strip()
            if candidate and candidate not in models:
                models.append(candidate)
        return models

    @property
    def openrouter_api_keys(self) -> list[str]:
        """Configured OpenRouter keys in priority order, with duplicates removed."""
        keys: list[str] = []
        for candidate in (self.openrouter_api_key, self.openrouter_api_key_backup):
            normalized = str(candidate or "").strip()
            if normalized and normalized not in keys:
                keys.append(normalized)
        return keys

    tokenizers_parallelism: str = "false"
    
    # Twelve Data (Live Price)
    twelvedata_api_key: Optional[str] = None

    # Inference sentiment adjustment (aggressive but capped)
    inference_sentiment_multiplier_max: float = 2.0
    inference_sentiment_multiplier_min: float = 0.5
    inference_sentiment_news_ref: int = 30
    inference_sentiment_power_ref: float = 0.20
    inference_tiny_signal_threshold: float = 0.0015
    inference_tiny_signal_floor: float = 0.0025
    inference_return_cap: float = 0.02
    
    # LLM Sentiment Analysis
    # Deprecated - kept for backward compatibility
    llm_sentiment_model: str = "nvidia/nemotron-3.5-lightning:free"
    
    # Pipeline trigger authentication
    pipeline_trigger_secret: Optional[str] = None
    pipeline_orphan_timeout_minutes: int = 120
    xgb_artifact_source: str = "auto"  # auto | db_required | filesystem
    
    # Faz 2: Market cut-off for news aggregation
    market_timezone: str = "America/New_York"  # NYSE timezone
    market_close_time: str = "16:00"  # 4 PM ET
    cutoff_buffer_minutes: int = 30  # Allow 30 min after close for late news

    # TFT-ASRO Deep Learning
    tft_enabled: bool = True
    tft_embedding_batch_size: int = 64
    tft_pca_dim: int = 8
    tft_embedding_backfill_days: int = 30
    tft_train_on_pipeline: bool = False
    nasdaq_data_link_api_key: Optional[str] = None
    
    def _load_symbol_set_file(self, set_name: str) -> Optional[dict]:
        """Load symbol set from JSON file. Returns None on error."""
        try:
            # Path relative to backend root
            backend_root = Path(__file__).resolve().parent.parent
            symbol_file = backend_root / "config" / "symbol_sets" / f"{set_name}.json"
            
            if not symbol_file.exists():
                logger.warning(f"Symbol set file not found: {symbol_file}")
                return None
            
            with open(symbol_file) as f:
                data = json.load(f)
            
            symbols = data.get("symbols", [])
            if not symbols:
                logger.warning(f"Symbol set {set_name} has empty symbols list")
                return None
            
            return data
            
        except Exception as e:
            logger.error(f"Error loading symbol set {set_name}: {e}")
            return None
    
    def _compute_symbols_hash(self, symbols: list[str]) -> str:
        """Compute deterministic hash of symbol list."""
        canonical = json.dumps(sorted(symbols), sort_keys=True)
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()[:16]}"
    
    @property
    def training_symbols(self) -> list[str]:
        """
        Symbols for ML training - loaded from symbol set file.
        Falls back to dashboard symbols on error.
        """
        data = self._load_symbol_set_file(self.symbol_set)
        if data:
            symbols = data.get("symbols", [])
            logger.info(f"Loaded training symbols from file: {self.symbol_set}.json ({len(symbols)}) hash={self._compute_symbols_hash(symbols)}")
            return symbols
        
        # Fallback to env variable
        logger.warning(f"Falling back to YFINANCE_SYMBOLS for training")
        return self.symbols_list
    
    @property
    def training_symbols_source(self) -> str:
        """Source of training symbols for audit."""
        data = self._load_symbol_set_file(self.symbol_set)
        if data:
            return f"file:{self.symbol_set}.json"
        return "env:YFINANCE_SYMBOLS"
    
    @property
    def training_symbols_hash(self) -> str:
        """Hash of training symbols for audit."""
        return self._compute_symbols_hash(self.training_symbols)
    
    @property
    def symbols_list(self) -> list[str]:
        """
        Dashboard symbols - backward compatible with frontend.
        Always uses env variable (14 symbols).
        """
        return [s.strip() for s in self.yfinance_symbols.split(",") if s.strip()]

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        """Parse CORS origins from comma-separated environment configuration."""
        origins = [
            origin.strip()
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip()
        ]
        return origins or ["http://localhost:3000", "http://localhost:5173"]
    
    @property
    def target_symbol(self) -> str:
        """Primary symbol for predictions (first in list)."""
        symbols = self.symbols_list
        return symbols[0] if symbols else TARGET_SYMBOL

    @staticmethod
    def _sanitize_openrouter_model(model: Optional[str]) -> Optional[str]:
        """Map retired/dead OpenRouter free endpoints (e.g. recursive/flint-v1.0:free) to active fallbacks."""
        if not model:
            return None
        cleaned = model.strip()
        if cleaned.lower() == "recursive/flint-v1.0:free":
            return "nvidia/nemotron-3.5-super-vl:free"
        return cleaned

    @staticmethod
    def _first_non_empty(*values: Optional[str]) -> Optional[str]:
        """Return first non-empty string value."""
        for value in values:
            if value and value.strip():
                return value.strip()
        return None

    @property
    def resolved_scoring_model(self) -> str:
        """Preferred scoring model with backward-compatible fallback chain."""
        return (
            self._first_non_empty(
                self.openrouter_model_scoring_fast,
                self.openrouter_model_scoring,
                self.llm_sentiment_model,
                self.openrouter_model,
            )
            or "nvidia/nemotron-3.5-super-vl:free"
        )

    @property
    def resolved_scoring_fast_model(self) -> str:
        """Fast model used for primary sentiment scoring."""
        return self.resolved_scoring_model

    @property
    def resolved_scoring_reliable_model(self) -> str:
        """Reliable model used for escalation/retry on malformed outputs."""
        return (
            self._first_non_empty(
                self._sanitize_openrouter_model(self.openrouter_model_scoring_reliable),
                self.openrouter_model,
                self.llm_sentiment_model,
                self.openrouter_model_scoring,
            )
            or "google/gemma-4-31b-it:free"
        )

    @property
    def resolved_commentary_model(self) -> str:
        """Preferred commentary model with backward-compatible fallback chain."""
        return (
            self._first_non_empty(
                self.openrouter_model_commentary,
                self.openrouter_model,
                self.llm_sentiment_model,
            )
            or "google/gemma-4-31b-it:free"
        )

    @property
    def openrouter_fallback_models_list(self) -> list[str]:
        """
        Parse comma-separated fallback models.
        Empty/whitespace items are ignored.
        """
        if not self.openrouter_fallback_models:
            return []
        models: list[str] = []
        for raw in self.openrouter_fallback_models.split(","):
            sanitized = self._sanitize_openrouter_model(raw)
            if sanitized and sanitized not in models:
                models.append(sanitized)
        return models

    @property
    def resolved_translation_model(self) -> str:
        """Preferred OpenRouter model for Turkish translation fallback."""
        return (
            self._first_non_empty(
                self.openrouter_model_translation,
                "google/gemma-4-31b-it:free",
                self.resolved_commentary_model,
            )
            or "google/gemma-4-31b-it:free"
        )

    @property
    def openrouter_translation_fallback_models_list(self) -> list[str]:
        """Deduplicated OpenRouter fallback chain for Turkish translation."""
        models: list[str] = []
        raw_list = (self.openrouter_translation_fallback_models or "").split(",")
        for raw in raw_list:
            sanitized = self._sanitize_openrouter_model(raw)
            if sanitized and sanitized not in models and sanitized != self.resolved_translation_model:
                models.append(sanitized)
        backstop = self.resolved_commentary_model
        if backstop and backstop not in models and backstop != self.resolved_translation_model:
            models.append(backstop)
        return models


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def mask_api_key(text: str, settings: Settings = None) -> str:
    """
    Mask API keys in text to prevent leaking in logs.
    Replaces known API key patterns with masked versions.
    """
    import re
    
    if settings is None:
        settings = get_settings()
    
    result = text
    
    # Mask known API keys
    keys_to_mask = [
        settings.twelvedata_api_key,
        settings.openrouter_api_key,
        settings.openrouter_api_key_backup,
        settings.gemini_api_key,
        settings.ifm_api_key,
        settings.newsapi_key,
        settings.pipeline_trigger_secret,
    ]
    
    for key in keys_to_mask:
        if key and len(key) > 8:
            masked = f"{key[:4]}...{key[-4:]}"
            result = result.replace(key, masked)
    
    # Also mask any apikey= query params
    result = re.sub(r'apikey=[a-zA-Z0-9_-]+', 'apikey=***MASKED***', result)
    
    return result
