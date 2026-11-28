"""Pydantic schemas for the Long-Term Copper Outlook Engine (20D / 60D)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

StanceType = Literal["BULLISH", "NEUTRAL", "BEARISH"]
InstitutionalRatingType = Literal[
    "STRONG_OVERWEIGHT",
    "OVERWEIGHT",
    "NEUTRAL",
    "UNDERWEIGHT",
    "STRONG_UNDERWEIGHT",
]
PillarKeyType = Literal[
    "trend_structure",
    "usd_macro",
    "china_industrial_demand",
    "cross_asset_confirmation",
    "physical_positioning",
]
HorizonKeyType = Literal["20D", "60D", "120D"]
DisplayModeType = Literal["target_price", "regime_valuation"]
ValuationRegimeType = Literal["UNDERVALUED", "FAIR_VALUE", "OVERVALUED"]


class LongTermPillarMetric(BaseModel):
    """Single human-readable quantitative metric inside a macro scorecard pillar."""

    name: str
    value: Optional[float] = None
    formatted_value: str
    signal: StanceType


class LongTermMacroPillar(BaseModel):
    """Normalized directional score and key drivers for one macro pillar."""

    key: PillarKeyType
    label: str
    score: float = Field(..., ge=-1.0, le=1.0)
    score_pct: int = Field(..., ge=0, le=100)
    stance: StanceType
    summary: str
    metrics: list[LongTermPillarMetric] = Field(default_factory=list)


class LongTermMacroScorecard(BaseModel):
    """4-pillar macro factor scorecard summarizing current regime conditions."""

    composite_score: float = Field(..., ge=-1.0, le=1.0)
    composite_stance: StanceType
    pillars: dict[str, LongTermMacroPillar] = Field(default_factory=dict)


class LongTermDriverItem(BaseModel):
    """Top standardized feature contribution from the Ridge macro-trend model."""

    feature: str
    label: str
    pillar: str
    z_score: float
    contribution_return: float
    direction: StanceType


class LongTermEnsembleComponents(BaseModel):
    """Decomposition of the long-term forecast committee."""

    macro_ridge_return: float
    theta_damped_return: float
    macro_ridge_weight: float = Field(..., ge=0.0, le=1.0)
    theta_weight: float = Field(..., ge=0.0, le=1.0)
    realized_vol_annualized: float = Field(..., ge=0.0)
    horizon_vol: float = Field(..., ge=0.0)
    cqr_q10_width: float = Field(..., ge=0.0)
    cqr_q90_width: float = Field(..., ge=0.0)
    catboost_return: Optional[float] = None
    xgboost_return: Optional[float] = None
    mlp_plr_return: Optional[float] = None
    tree_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    mlp_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    shrinkage_alpha: Optional[float] = Field(None, ge=0.0, le=1.5)
    tabm_quantile_return: Optional[float] = None
    tabm_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    lgbm_quantile_return: Optional[float] = None
    lgbm_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    sign_magnitude_return: Optional[float] = None
    sign_magnitude_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    cqr_applied: Optional[bool] = None
    consensus_agreement: Optional[float] = Field(None, ge=0.0, le=1.0)
    dispersion_scale: Optional[float] = Field(None, ge=0.5, le=2.5)


class LongTermHorizonForecast(BaseModel):
    """Calibrated point, quantile, and regime forecast for one long-term horizon."""

    horizon_key: HorizonKeyType
    horizon_label: str
    horizon_days: int
    horizon_weeks: int
    target_date: Optional[str] = None
    reference_price: float
    target_price_q50: float
    expected_return: float = Field(..., description="Expected simple return as decimal (e.g. 0.035 = +3.5%).")
    expected_return_pct: float = Field(..., description="Expected simple return in percentage points (e.g. 3.5).")
    expected_log_return: float
    price_q10: float
    price_q25: float
    price_q75: float
    price_q90: float
    return_q10: float
    return_q25: float
    return_q75: float
    return_q90: float
    stance: StanceType
    institutional_rating: Optional[InstitutionalRatingType] = None
    display_mode: Optional[DisplayModeType] = None
    valuation_regime: Optional[ValuationRegimeType] = None
    asymmetry_ratio: Optional[float] = Field(
        None,
        description="Upside vs downside PI80 asymmetry ratio (price_q90 - spot) / max(spot - price_q10, 1e-4).",
    )
    core_asymmetry_ratio: Optional[float] = Field(
        None,
        description="Upside vs downside Core Band (Q25-Q75) asymmetry ratio (price_q75 - spot) / max(spot - price_q25, 1e-4).",
    )
    invalidation_trigger: Optional[str] = None
    prob_bullish: float = Field(..., ge=0.0, le=1.0)
    prob_neutral: float = Field(..., ge=0.0, le=1.0)
    prob_bearish: float = Field(..., ge=0.0, le=1.0)
    conviction: float = Field(..., ge=0.0, le=1.0)
    conviction_label: Literal["HIGH", "MEDIUM", "LOW"]
    regime_threshold_pct: float = Field(..., ge=0.0)
    signal_active: Optional[bool] = None
    scenario_mid_return: Optional[float] = None
    scenario_mid_price: Optional[float] = None
    scenario_target_return: Optional[float] = None
    scenario_target_price: Optional[float] = None
    invalidation_return: Optional[float] = None
    invalidation_price: Optional[float] = None
    components: LongTermEnsembleComponents
    key_drivers: list[LongTermDriverItem] = Field(default_factory=list)


class LongTermFoldMetrics(BaseModel):
    """Expanding-origin purged walk-forward fold telemetry."""

    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    n_train: int
    n_test: int
    n_non_overlapping: int
    directional_accuracy: float
    non_overlapping_da: float
    mae_vs_naive_zero: float
    mae_vs_theta: float
    sharpe_ratio: float
    pi80_coverage: float
    brier_score: float


class LongTermValidationSummary(BaseModel):
    """Purged horizon-matched OOS walk-forward summary for one horizon."""

    horizon_key: HorizonKeyType
    horizon_weeks: int
    purge_gap_weeks: int
    annualisation: float
    n_folds: int
    n_purged_oos_samples: int
    n_non_overlapping_samples: int
    directional_accuracy: float
    non_overlapping_da: float
    mae_vs_naive_zero: float
    mae_vs_theta: float
    theta_directional_accuracy: float
    sharpe_ratio: float
    non_overlapping_sharpe: float
    pi80_coverage: float
    pi50_coverage: float
    pinball_loss_mean: float
    pinball_skill_vs_empirical: float
    brier_score: float
    brier_score_prior_baseline: Optional[float] = Field(
        None, description="Brier score of the training class-frequency prior on the same OOS rows."
    )
    regime_accuracy: float
    quantile_crossing_rate: float
    sized_sharpe_ratio: Optional[float] = None
    magnitude_ratio: Optional[float] = None
    pearson_r: Optional[float] = None
    madl_skill: Optional[float] = None
    direction_magnitude_score: Optional[float] = None
    crps_skill: Optional[float] = None
    winkler_skill: Optional[float] = None
    cc_p_value: Optional[float] = None
    mz_beta: Optional[float] = None
    pt_p_value: Optional[float] = None
    cw_p_value: Optional[float] = None
    balanced_da: Optional[float] = None
    delta_cer_bps: Optional[float] = None
    dsr: Optional[float] = None
    ccc: Optional[float] = None
    high_conviction_da: Optional[float] = None
    consensus_active_da: Optional[float] = None
    consensus_active_coverage: Optional[float] = None
    real_hit_40: Optional[float] = None
    big_real_hit_40: Optional[float] = None
    tiny_false_hit_rate: Optional[float] = None
    r2_zero: Optional[float] = None
    scenario_rh40: Optional[float] = None
    scenario_profit_factor: Optional[float] = None
    quality_gate_passed: Optional[bool] = None
    quality_gate_score: Optional[float] = None
    quality_gate_reasons: list[str] = Field(default_factory=list)
    quality_gate_warnings: list[str] = Field(default_factory=list)
    folds: list[LongTermFoldMetrics] = Field(default_factory=list)


class LongTermDataWindow(BaseModel):
    """Metadata describing the historical weekly dataset used to build the outlook."""

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    weekly_bars: int = 0
    years_covered: float = 0.0
    fred_macro_enabled: bool = False
    physical_data_enabled: bool = False
    cot_positioning_enabled: bool = False
    symbols_used: list[str] = Field(default_factory=list)


class LongTermOutlookResponse(BaseModel):
    """Snapshot-only API response contract for GET /api/outlook/long-term/{symbol}."""

    status: Literal["ok", "unavailable"]
    symbol: str
    as_of_date: Optional[str] = None
    generated_at: Optional[str] = None
    model_version: Optional[str] = None
    source: Literal["snapshot", "unavailable"]
    current_price: Optional[float] = None
    available_horizons: list[str] = Field(default_factory=lambda: ["20D", "60D", "120D"])
    default_horizon: str = "60D"
    data_window: Optional[LongTermDataWindow] = None
    horizons: dict[str, LongTermHorizonForecast] = Field(default_factory=dict)
    macro_scorecard: Optional[LongTermMacroScorecard] = None
    validation: dict[str, LongTermValidationSummary] = Field(default_factory=dict)
    message: Optional[str] = None
