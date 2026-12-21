"""
Pydantic schemas for API request/response validation.
These schemas define the contract between backend and frontend.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class Influencer(BaseModel):
    """Top feature influencer in the model."""
    feature: str = Field(..., description="Raw feature identifier (e.g. CL=F_lag_ret1_2)")
    importance: float = Field(..., ge=0, le=1, description="Normalized importance score")
    label: Optional[str] = Field(None, description="Short, user-facing label")
    description: Optional[str] = Field(None, description="Longer human-readable description")
    category: Optional[str] = Field(None, description="High-level bucket (Momentum, Macro, ...)")
    time_horizon: Optional[str] = Field(None, description="Lookback horizon, e.g. '14d'")


class DataQuality(BaseModel):
    """Data quality metrics for transparency."""
    news_count_7d: int = Field(..., ge=0, description="Number of news articles in last 7 days")
    missing_days: int = Field(..., ge=0, description="Number of missing trading days")
    coverage_pct: int = Field(..., ge=0, le=100, description="Data coverage percentage")
    language_filtered: Optional[int] = Field(None, description="Articles filtered by language")


class VolatilityStressBlock(BaseModel):
    """Causal forward volatility & market stress telemetry."""
    enabled: bool = True
    regime: str = Field(..., description="CALM | ELEVATED | HIGH_STRESS")
    har_vol5_pct: Optional[float] = Field(None, description="Expected 5D volatility (%)")
    rv20_vol5_pct: Optional[float] = Field(None, description="20D realized 5D baseline volatility (%)")
    stress_ratio: Optional[float] = Field(None, description="vol5 / rv20_vol5 ratio")
    shock_score: Optional[float] = Field(None, description="Causal structural shock probability")
    shock_percentile: Optional[float] = Field(None, description="Train-referenced shock percentile (0..100)")
    vol_percentile: Optional[float] = Field(None, description="Train-referenced 5D volatility percentile (0..100)")
    vol_surge_prob: Optional[float] = Field(None, description="Causal 5D volatility surge probability")
    tail_risk_score: Optional[float] = Field(None, description="Combined shock + vol-surge tail stress score")
    risk_budget_mult: Optional[float] = Field(None, description="Recommended regime risk budget multiplier")
    engine_version: Optional[str] = Field(None, description="Volatility stress engine version")
    vol_scale_source: Optional[str] = Field(None, description="har_gjr | realized_vol_20d")


class Tactical5DScenarioBlock(BaseModel):
    """Decoupled 5D Triple-Barrier probability, MFE/MAE excursion, and conditional scenario block."""
    enabled: bool = True
    engine_version: Optional[str] = Field(None, description="Tactical 5D engine version")
    stance: str = Field(..., description="BULLISH | BEARISH | RANGE_BOUND")
    signal_active: bool = False
    prob_bull: Optional[float] = Field(None, ge=0.0, le=1.0)
    prob_range: Optional[float] = Field(None, ge=0.0, le=1.0)
    prob_bear: Optional[float] = Field(None, ge=0.0, le=1.0)
    mfe_5d_return: Optional[float] = None
    mae_5d_return: Optional[float] = None
    mfe_5d_price: Optional[float] = None
    mae_5d_price: Optional[float] = None
    excursion_asymmetry: Optional[float] = None
    conditional_bull_return: Optional[float] = None
    conditional_bear_return: Optional[float] = None
    expected_return_unconditional: Optional[float] = None
    primary_scenario_return: Optional[float] = None
    primary_scenario_price: Optional[float] = None
    invalidation_return: Optional[float] = None
    invalidation_price: Optional[float] = None
    risk_reward_ratio: Optional[float] = None
    skew_tilt: Optional[float] = None
    barrier_kappa: Optional[float] = None


class DirectionalCorridorBlock(BaseModel):
    """Directional 5D quantile slice (LT-style) gated by Tactical 5D v8 stance."""
    mode: str = Field(..., description="bull_target | bear_target | hold_zone")
    zone_low_return: Optional[float] = None
    zone_high_return: Optional[float] = None
    zone_low_price: Optional[float] = None
    zone_high_price: Optional[float] = None
    invalidation_return: Optional[float] = None
    invalidation_price: Optional[float] = None
    hold_low_return: Optional[float] = None
    hold_high_return: Optional[float] = None
    hold_low_price: Optional[float] = None
    hold_high_price: Optional[float] = None


class WeeklyForecastBlock(BaseModel):
    """Weekly-first TFT public forecast block using simple returns."""
    horizon: str = Field("5D")
    expected_return: float
    q10_return: Optional[float] = None
    q25_return: Optional[float] = None
    q75_return: Optional[float] = None
    q90_return: Optional[float] = None
    calibrated: bool = False
    calibration_adjustment: Optional[float] = None
    direction: Optional[str] = Field(None, description="BULLISH | BEARISH | NEUTRAL")
    signal_state: Optional[str] = Field(
        None,
        description="NO_EDGE | SLIGHT_BULLISH | STRONG_BULLISH | SLIGHT_BEARISH | STRONG_BEARISH",
    )
    has_directional_edge: Optional[bool] = Field(None, description="True only when |expected_return| exceeds the 5D noise band")
    neutral_band_pct: Optional[float] = Field(None, description="Symmetric 5D neutral noise band in percent")
    cone_skew_ratio: Optional[float] = Field(None, description="80% cone upside/downside tail ratio max(q90,0)/max(-q10,0)")
    cone_skew_label: Optional[str] = Field(None, description="UPSIDE_SKEW | DOWNSIDE_SKEW | BALANCED")
    t1_impulse: Optional[str] = None
    t1_return: Optional[float] = None
    regime: Optional[str] = None
    volatility_stress: Optional[VolatilityStressBlock] = None
    tactical_5d: Optional[Tactical5DScenarioBlock] = None
    directional_corridor: Optional[DirectionalCorridorBlock] = None


class AnalysisReport(BaseModel):
    """
    Full analysis report returned by /api/analysis.
    
    Faz 1: Snapshot-only mode - fields may be null in degraded states.
    Check quality_state to determine data freshness.
    """
    symbol: str = Field(..., description="Trading symbol (e.g., HG=F)")
    
    # Core prediction data (nullable for degraded modes)
    current_price: Optional[float] = Field(None, description="Most recent finite closing price")
    predicted_return: Optional[float] = Field(0.0, description="Predicted next-day return")
    raw_predicted_return: Optional[float] = Field(
        None, description="Raw model output converted to return before sentiment adjustment"
    )
    sentiment_multiplier: Optional[float] = Field(
        None, description="Sentiment-driven multiplier applied to raw predicted return"
    )
    sentiment_adjustment_applied: Optional[bool] = Field(
        None, description="Whether sentiment adjustment layer altered predicted return"
    )
    predicted_return_capped: Optional[bool] = Field(
        None, description="Whether final predicted return was clipped by safety cap"
    )
    predicted_price: Optional[float] = Field(None, description="Predicted next-day price")
    baseline_price: Optional[float] = Field(None, description="Historical close used to convert return into price")
    baseline_price_date: Optional[str] = Field(None, description="Date of the historical baseline close")
    target_type: Optional[str] = Field(None, description="Model output semantics")
    price_source: Optional[str] = Field(None, description="Source of current and baseline prices")
    price_basis: Optional[str] = Field(None, description="Explicit predicted-price equation")
    artifact_version: Optional[str] = Field(None, description="Active XGBoost artifact version")
    confidence_lower: Optional[float] = Field(0.0, description="Lower bound of confidence interval")
    confidence_upper: Optional[float] = Field(0.0, description="Upper bound of confidence interval")
    sentiment_index: Optional[float] = Field(0.0, description="Current sentiment index (-1 to 1)")
    sentiment_label: Optional[str] = Field("Neutral", description="Sentiment label: Bullish, Bearish, or Neutral")
    weekly_forecast: Optional[WeeklyForecastBlock] = Field(None, description="Weekly-first TFT forecast block")
    
    # Feature influencers (may be empty)
    top_influencers: list[Influencer] = Field(default_factory=list, description="Top feature influencers")
    
    # Data quality (always present)
    data_quality: Optional[DataQuality] = Field(None, description="Data quality metrics")
    
    # Timestamps
    generated_at: Optional[str] = Field(None, description="ISO timestamp of report generation")
    
    # Faz 1: Quality state fields
    quality_state: Optional[str] = Field("ok", description="Snapshot quality: ok, stale, missing")
    model_state: Optional[str] = Field("ok", description="Model status: ok, degraded, offline")
    snapshot_age_hours: Optional[float] = Field(None, description="Hours since snapshot was generated")
    message: Optional[str] = Field(None, description="Human-readable status message")

    class Config:
        json_schema_extra = {
            "example": {
                "symbol": "HG=F",
                "current_price": 4.2534,
                "predicted_return": 0.0123,
                "predicted_price": 4.3057,
                "confidence_lower": 4.1892,
                "confidence_upper": 4.4222,
                "sentiment_index": 0.1523,
                "sentiment_label": "Bullish",
                "top_influencers": [
                    {"feature": "DX-Y.NYB_ret1", "importance": 0.23, "description": "US Dollar Index Return"},
                    {"feature": "sentiment__index", "importance": 0.18, "description": "Market Sentiment Index"}
                ],
                "data_quality": {
                    "news_count_7d": 45,
                    "missing_days": 0,
                    "coverage_pct": 100
                },
                "generated_at": "2026-01-02T09:00:00Z",
                "quality_state": "ok",
                "model_state": "ok",
                "snapshot_age_hours": 2.5
            }
        }


class HistoryDataPoint(BaseModel):
    """Single data point in history response."""
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    price: float = Field(..., description="Closing price")
    sentiment_index: Optional[float] = Field(None, description="Sentiment index (can be 0.0)")
    sentiment_news_count: Optional[int] = Field(None, description="Number of news articles")


class HistoryResponse(BaseModel):
    """Historical price and sentiment data for charts."""
    symbol: str = Field(..., description="Trading symbol")
    data: list[HistoryDataPoint] = Field(..., description="Historical data points")

    class Config:
        json_schema_extra = {
            "example": {
                "symbol": "HG=F",
                "data": [
                    {"date": "2025-12-01", "price": 4.15, "sentiment_index": 0.05, "sentiment_news_count": 12},
                    {"date": "2025-12-02", "price": 4.18, "sentiment_index": -0.02, "sentiment_news_count": 8},
                ]
            }
        }


class HealthResponse(BaseModel):
    """System health check response."""
    status: str = Field(..., description="Health status: healthy, degraded, unhealthy")
    db_type: str = Field(..., description="Database type (sqlite, postgresql, etc.)")
    models_found: int = Field(..., ge=0, description="Number of trained models found")
    pipeline_locked: bool = Field(..., description="Whether pipeline is currently locked")
    timestamp: str = Field(..., description="Current server timestamp")
    news_count: Optional[int] = Field(None, description="Total news articles in database")
    price_bars_count: Optional[int] = Field(None, description="Total price bars in database")
    
    # Faz 1: Queue and snapshot observability
    redis_ok: Optional[bool] = Field(None, description="Redis queue connectivity")
    last_snapshot_age_seconds: Optional[int] = Field(None, description="Age of last analysis snapshot in seconds")

    # Added 2026-04: ingestion + pipeline freshness so the System page can
    # surface "why is the forecast stale?" at a glance.
    #
    # Naming is deliberate — each timestamp answers a different question and
    # they are NOT interchangeable:
    #   * last_pipeline_run_at       → when the worker actually completed
    #   * last_snapshot_generated_at → when /api/analysis was last refreshed
    #   * last_tft_prediction_at     → when the TFT snapshot was produced
    #   * tft_model_trained_at       → when the TFT checkpoint was (re)trained
    #   * tft_reference_price_date   → close date the latest forecast is anchored to
    #   * price_bar_latest_date      → most recent HG=F OHLC bar we have ingested
    last_pipeline_run_at: Optional[str] = Field(
        None,
        description=(
            "ISO timestamp of the most recent pipeline run that actually "
            "completed on the worker (from pipeline_run_metrics)."
        ),
    )
    last_pipeline_status: Optional[str] = Field(
        None, description="Outcome of the most recent pipeline run (ok, failed, running)"
    )
    last_snapshot_generated_at: Optional[str] = Field(
        None,
        description="ISO timestamp of the latest XGBoost analysis snapshot (AnalysisSnapshot.generated_at).",
    )
    last_tft_prediction_at: Optional[str] = Field(
        None,
        description="ISO timestamp of the latest persisted TFT prediction snapshot.",
    )
    tft_model_trained_at: Optional[str] = Field(
        None,
        description="ISO timestamp of the most recent TFT checkpoint training completion.",
    )
    tft_reference_price_date: Optional[str] = Field(
        None,
        description="Close date (YYYY-MM-DD) that the latest TFT forecast is anchored to.",
    )
    price_bar_latest_date: Optional[str] = Field(
        None, description="Date (YYYY-MM-DD) of the most recent PriceBar for the target"
    )
    price_bar_staleness_days: Optional[int] = Field(
        None, description="Calendar days between today and the latest PriceBar"
    )
    accel_backend: Optional[str] = Field(
        None, description="Active native compute acceleration backend (rust_pyo3 or native_c_simd)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "db_type": "postgresql",
                "models_found": 1,
                "pipeline_locked": False,
                "timestamp": "2026-01-02T10:00:00Z",
                "news_count": 1250,
                "price_bars_count": 1460,
                "redis_ok": True,
                "last_snapshot_age_seconds": 3600
            }
        }


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str = Field(..., description="Error message")
    error_code: Optional[str] = Field(None, description="Error code for programmatic handling")

    class Config:
        json_schema_extra = {
            "example": {
                "detail": "Model not found. Please run 'make train' first.",
                "error_code": "MODEL_NOT_FOUND"
            }
        }


class ConsensusSignal(BaseModel):
    """Consensus signal combining XGBoost (1D diagnostic) and TFT (5D primary)."""
    consensus_direction: str = Field(..., description="BULLISH, BEARISH, or NEUTRAL")
    confidence: str = Field(..., description="HIGH, MEDIUM, or LOW")
    position_scale: float = Field(..., description="0.0 to 1.0 scaling factor for position sizing")
    blended_return: float = Field(..., description="Blended expected return from both models")
    xgb_return_raw: float = Field(..., description="Raw XGBoost predicted 1D return")
    xgb_return_adjusted: float = Field(..., description="Debiased XGBoost predicted 1D return")
    tft_return: float = Field(..., description="TFT-ASRO primary 5D median predicted return")
    xgb_direction: int = Field(..., description="-1, 0, or 1")
    tft_direction: int = Field(..., description="-1, 0, or 1")
    tft_horizon: Optional[str] = Field("5D", description="Primary TFT horizon ('5D' or 'none')")
    xgb_horizon: Optional[str] = Field("1D", description="XGBoost diagnostic horizon ('1D')")
    tft_degraded: bool = Field(False, description="True when TFT snapshot was missing, unhealthy, or stale")
    degraded_reasons: List[str] = Field(default_factory=list, description="Reasons TFT snapshot was excluded from consensus")


class QualityGateResponse(BaseModel):
    """Quality gate results for TFT-ASRO."""
    passed: bool = Field(..., description="Whether the model passed the quality gate")
    reasons: List[str] = Field(default_factory=list, description="Reasons for failure, if any")
    warnings: List[str] = Field(
        default_factory=list,
        description="Non-blocking model stability warnings",
    )
    metrics: Dict[str, float] = Field(default_factory=dict, description="Key metrics evaluated (DA, Sharpe, VR)")


class VariableImportance(BaseModel):
    """TFT variable importance."""
    feature: str = Field(..., description="Feature name")
    importance: float = Field(..., description="Normalized importance score")
    label: Optional[str] = Field(None, description="Short, user-facing label")
    description: Optional[str] = Field(None, description="Longer human-readable description")
    category: Optional[str] = Field(None, description="High-level bucket (Momentum, Trend, Macro, ...)")
    time_horizon: Optional[str] = Field(None, description="Lookback horizon, e.g. '14d'")


class TFTModelSummaryResponse(BaseModel):
    """TFT model training and evaluation summary."""
    symbol: str = Field(..., description="Target symbol")
    trained_at: Optional[str] = Field(None, description="ISO timestamp of training completion")
    checkpoint_path: str = Field(..., description="Path to the best model checkpoint")
    config: Dict[str, Any] = Field(default_factory=dict, description="Model configuration parameters")
    metrics: Dict[str, float] = Field(default_factory=dict, description="Test metrics from training")
    variable_importance: List[VariableImportance] = Field(default_factory=list, description="Top feature importance scores")
    variable_importance_method: Optional[str] = Field(
        None,
        description=(
            "Source of `variable_importance`: `vsn_encoder` (TFT variable-selection "
            "weights persisted at promotion) or `mrmr` (feature-selection scores from "
            "the latest artifact); `null` when neither is available."
        ),
    )
    quality_gate: Optional[QualityGateResponse] = Field(None, description="Quality gate evaluation results")


class BacktestReportResponse(BaseModel):
    """Latest backtest report results."""
    available: bool = Field(True, description="Whether a TFT backtest report exists")
    message: Optional[str] = Field(None, description="Status or empty-state guidance message")
    report_date: Optional[str] = Field(None, description="ISO timestamp of report generation")
    summary_metrics: Dict[str, Any] = Field(default_factory=dict, description="Overall backtest metrics")
    window_metrics: List[Dict[str, Any]] = Field(default_factory=list, description="Metrics per rolling window")
    theta_comparison: Optional[Dict[str, Any]] = Field(None, description="Comparison with Theta baseline")
    verdict: Optional[str] = Field(None, description="TFT_SUPERIOR, THETA_SUPERIOR, or MIXED")


# =============================================================================
# News Intelligence schemas
# =============================================================================


class NewsFinbertProbs(BaseModel):
    """FinBERT class probability triplet for a news article."""
    pos: float = Field(..., ge=0, le=1)
    neu: float = Field(..., ge=0, le=1)
    neg: float = Field(..., ge=0, le=1)


class NewsSentimentBlock(BaseModel):
    """Per-article sentiment payload shipped to the frontend feed."""
    label: Optional[str] = Field(None, description="BULLISH | BEARISH | NEUTRAL")
    final_score: Optional[float] = Field(None, description="Ensemble score in [-1, 1]")
    impact_score_llm: Optional[float] = Field(None, description="LLM-only impact in [-1, 1]")
    confidence: Optional[float] = Field(None, description="Calibrated confidence in [0, 1]")
    relevance: Optional[float] = Field(None, description="Relevance to copper market in [0, 1]")
    event_type: Optional[str] = Field(None, description="LLM event type bucket")
    finbert: Optional[NewsFinbertProbs] = Field(None, description="FinBERT probability triplet")
    reasoning: Optional[str] = Field(None, description="Short textual rationale from the LLM")
    scored_at: Optional[str] = Field(None, description="ISO timestamp when the score was written")
    scoring_mode: Optional[str] = Field(None, description="llm | deterministic_fallback")
    model_name: Optional[str] = Field(None, description="Actual model that produced the score")
    fallback_reason: Optional[str] = Field(None, description="Categorized fallback cause")


class NewsItemTranslation(BaseModel):
    """Cached localized copy for a single news article."""
    title: Optional[str] = None
    description: Optional[str] = None
    reasoning: Optional[str] = None


class NewsItem(BaseModel):
    """Single article row in the news feed."""
    id: int = Field(..., description="news_processed id (stable frontend key)")
    raw_id: Optional[int] = Field(None, description="news_raw id for debugging")
    title: str
    description: Optional[str] = None
    url: Optional[str] = None
    channel: str = Field(
        ..., description="Ingestion channel (google_news, newsapi, ...)"
    )
    publisher: Optional[str] = Field(
        None, description="Original publisher extracted from raw_payload.source"
    )
    source_feed: Optional[str] = Field(None, description="RSS query / feed identifier")
    published_at: Optional[str] = Field(None, description="ISO timestamp")
    fetched_at: Optional[str] = Field(None, description="ISO timestamp")
    language: Optional[str] = None
    sentiment: Optional[NewsSentimentBlock] = None
    translations: Optional[Dict[str, NewsItemTranslation]] = None


class NewsListResponse(BaseModel):
    """Paginated news feed response."""
    items: List[NewsItem] = Field(default_factory=list)
    total: int = Field(..., description="Total rows matching filters (for pagination)")
    limit: int = Field(...)
    offset: int = Field(...)
    has_more: bool = Field(...)
    generated_at: str = Field(..., description="ISO timestamp the response was built")
    as_of: str = Field(..., description="Stable pagination cutoff timestamp")
    data_as_of: Optional[str] = Field(None, description="Latest sentiment timestamp included")
    filters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Echo of the filter args applied server-side",
    )


class NewsStatsResponse(BaseModel):
    """Aggregate stats for the news intelligence sidebar header."""
    window_hours: int = Field(..., description="Rolling window used for aggregation")
    total_articles: int = Field(..., ge=0)
    scored_articles: int = Field(..., ge=0)
    label_distribution: Dict[str, int] = Field(
        default_factory=dict, description="BULLISH/BEARISH/NEUTRAL counts"
    )
    event_type_distribution: Dict[str, int] = Field(default_factory=dict)
    channel_distribution: Dict[str, int] = Field(
        default_factory=dict, description="google_news / newsapi counts"
    )
    top_publishers: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="[{publisher, count, avg_final_score}]",
    )
    avg_final_score: Optional[float] = None
    avg_confidence: Optional[float] = None
    avg_relevance: Optional[float] = None
    generated_at: str = Field(...)


class CatalystHeadline(BaseModel):
    """Representative high-impact article in a catalyst event cluster."""
    title: str
    publisher: str
    published_at: str
    impact_score: float
    url: Optional[str] = None


class CatalystCluster(BaseModel):
    """Cluster of high-relevance, high-impact articles sharing an event_type."""
    event_type: str
    label: str
    direction: str
    article_count_72h: int = Field(..., ge=0)
    article_count_24h: int = Field(..., ge=0)
    distinct_sources: int = Field(..., ge=0)
    avg_impact: float
    max_abs_impact: float
    avg_relevance: float
    avg_confidence: float
    severity_score: float = Field(..., ge=0.0, le=1.0)
    corroborated: bool = False
    latest_published_at: str
    top_headlines: List[CatalystHeadline] = Field(default_factory=list)


class CatalystRadarResponse(BaseModel):
    """Multi-source 0-72h exogenous catalyst radar payload."""
    status: str = Field(..., description="QUIET | WATCH | CATALYST_ACTIVE")
    cone_override_warning: bool = False
    cone_warning_message: Optional[str] = None
    dominant_cluster: Optional[CatalystCluster] = None
    active_clusters: List[CatalystCluster] = Field(default_factory=list)
    net_shock_balance: float = 0.0
    window_hours: int = 72
    active_window_hours: int = 24
    total_high_impact_articles: int = 0
    generated_at: str
    narrative_shock_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    publisher_burst_z: Optional[float] = None
    sentiment_dispersion: Optional[float] = None
    sentiment_dispersion_z: Optional[float] = None
    supply_share_z: Optional[float] = None
    volatility_risk_tier: str = Field(
        default="NORMAL",
        description="NORMAL | ELEVATED | HIGH",
    )
    headline_regime: str = Field(
        default="QUIET",
        description=(
            "QUIET | NARRATIVE_SHIFT | CORROBORATED_CATALYST | "
            "EXOGENOUS_BEAR_SHOCK | CROWDED_BULL_EXHAUSTION"
        ),
    )
    exhaustion_warning: bool = False
    exhaustion_message: Optional[str] = None


class CuprumExplainDateResponse(BaseModel):
    """Cache-first historical session note for Cuprum Recent Memory."""

    symbol: str
    date: str
    locale: str
    note: str
    source: str = Field(..., description="precomputed | db_cache | llm | deterministic_fallback")
    cached: bool = False
    price_return_1d_pct: Optional[float] = None
    price_return_5d_pct: Optional[float] = None
    headline_count: int = 0
    model_name: Optional[str] = None
    rate_limited: bool = False

