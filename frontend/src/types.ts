/**
 * TypeScript type definitions matching backend Pydantic schemas
 */

export interface Influencer {
  feature: string;
  importance: number;
  label?: string;
  description?: string;
  category?: string;
  time_horizon?: string;
}

export interface DataQuality {
  news_count_7d: number;
  missing_days: number;
  coverage_pct: number;
  language_filtered?: number;
}

export interface AnalysisReport {
  symbol: string;
  current_price: number | null;
  predicted_return: number;
  predicted_price: number | null;
  baseline_price?: number | null;
  baseline_price_date?: string | null;
  target_type?: string | null;
  price_source?: string | null;
  price_basis?: string | null;
  artifact_version?: string | null;
  confidence_lower: number | null;
  confidence_upper: number | null;
  sentiment_index: number;
  sentiment_label: 'Bullish' | 'Bearish' | 'Neutral';
  top_influencers: Influencer[];
  data_quality: DataQuality;
  generated_at: string;
}

export interface VolatilityStressBlock {
  enabled?: boolean;
  regime: 'CALM' | 'ELEVATED' | 'HIGH_STRESS' | string;
  har_vol5_pct?: number | null;
  rv20_vol5_pct?: number | null;
  stress_ratio?: number | null;
  shock_score?: number | null;
  shock_percentile?: number | null;
  vol_percentile?: number | null;
  vol_surge_prob?: number | null;
  tail_risk_score?: number | null;
  risk_budget_mult?: number | null;
  engine_version?: string | null;
  vol_scale_source?: string | null;
}

export interface Tactical5DScenarioBlock {
  enabled?: boolean;
  engine_version?: string | null;
  stance: 'BULLISH' | 'BEARISH' | 'RANGE_BOUND' | string;
  signal_active?: boolean;
  prob_bull?: number | null;
  prob_range?: number | null;
  prob_bear?: number | null;
  mfe_5d_return?: number | null;
  mae_5d_return?: number | null;
  mfe_5d_price?: number | null;
  mae_5d_price?: number | null;
  excursion_asymmetry?: number | null;
  conditional_bull_return?: number | null;
  conditional_bear_return?: number | null;
  expected_return_unconditional?: number | null;
  primary_scenario_return?: number | null;
  primary_scenario_price?: number | null;
  invalidation_return?: number | null;
  invalidation_price?: number | null;
  risk_reward_ratio?: number | null;
  skew_tilt?: number | null;
  barrier_kappa?: number | null;
  z_dir?: number | null;
  z_phys?: number | null;
  z_signal?: number | null;
  pillar_alignment?: string | null;
}

export interface VolRegimeGateBlock {
  enabled?: boolean;
  gate_high_vol?: number | null;
  gate_high_vol_pct?: number | null;
  active_branch?: 'high_vol_mean_reversion' | 'low_vol_miners_spread' | 'balanced_transition' | string | null;
  low_vol_return?: number | null;
  high_vol_return?: number | null;
  blended_return?: number | null;
  branches_disagree?: boolean | null;
}

export interface ModelDiagnosticsBlock {
  tft_raw_return?: number | null;
  ridge_return?: number | null;
  ridge_prior_type?: string | null;
  hybrid_applied?: boolean | null;
  chronos_return?: number | null;
  chronos_applied?: boolean | null;
  weights?: {
    tft?: number | null;
    ridge?: number | null;
    chronos?: number | null;
  } | null;
  vol_regime_gate?: VolRegimeGateBlock | null;
}

export interface DirectionalCorridorBlock {
  mode: 'bull_target' | 'bear_target' | 'hold_zone' | string;
  zone_low_return?: number | null;
  zone_high_return?: number | null;
  zone_low_price?: number | null;
  zone_high_price?: number | null;
  invalidation_return?: number | null;
  invalidation_price?: number | null;
  hold_low_return?: number | null;
  hold_high_return?: number | null;
  hold_low_price?: number | null;
  hold_high_price?: number | null;
}

export interface WeeklyForecastBlock {
  horizon: "5D";
  expected_return: number;
  q10_return?: number | null;
  q25_return?: number | null;
  q75_return?: number | null;
  q90_return?: number | null;
  calibrated: boolean;
  calibration_adjustment?: number | null;
  direction?: 'BULLISH' | 'BEARISH' | 'NEUTRAL' | string | null;
  signal_state?: 'NO_EDGE' | 'SLIGHT_BULLISH' | 'STRONG_BULLISH' | 'SLIGHT_BEARISH' | 'STRONG_BEARISH' | string | null;
  has_directional_edge?: boolean | null;
  neutral_band_pct?: number | null;
  cone_skew_ratio?: number | null;
  cone_skew_label?: 'UPSIDE_SKEW' | 'DOWNSIDE_SKEW' | 'BALANCED' | string | null;
  t1_impulse?: "BULLISH" | "BEARISH" | "NEUTRAL" | string;
  t1_return?: number | null;
  regime?: string | null;
  volatility_stress?: VolatilityStressBlock | null;
  tactical_5d?: Tactical5DScenarioBlock | null;
  directional_corridor?: DirectionalCorridorBlock | null;
  model_diagnostics?: ModelDiagnosticsBlock | null;
}

export interface HistoryDataPoint {
  date: string;
  price: number;
  sentiment_index: number | null;
  sentiment_news_count: number | null;
}

export interface HistoryResponse {
  symbol: string;
  data: HistoryDataPoint[];
}

export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  db_type: string;
  models_found: number;
  pipeline_locked: boolean;
  timestamp: string;
  news_count?: number;
  price_bars_count?: number;
  redis_ok?: boolean | null;
  last_snapshot_age_seconds?: number | null;
  /** Worker pipeline run timestamps (see HealthResponse docstring). */
  last_pipeline_run_at?: string | null;
  last_pipeline_status?: 'ok' | 'running' | 'failed' | 'stale' | string | null;
  last_snapshot_generated_at?: string | null;
  last_tft_prediction_at?: string | null;
  tft_model_trained_at?: string | null;
  tft_reference_price_date?: string | null;
  price_bar_latest_date?: string | null;
  price_bar_staleness_days?: number | null;
}

export type LoadingState = 'idle' | 'loading' | 'success' | 'error';

export interface CuprumDailyDialogue {
  mood?: string | null;
  greeting?: string | null;
  drivers_reply?: string | null;
  outlook_reply?: string | null;
  worry_reply?: string | null;
  board_read_reply?: string | null;
  long_term_reply?: string | null;
  catalyst_reply?: string | null;
  headline?: string | null;
  memory_notes?: Record<string, string> | null;
}

export interface CommentarySections {
  synthesis: string;
  risks: string[];
  opportunities: string[];
  xai_brief?: string | null;
  bias_warning?: string | null;
  cuprum_daily?: CuprumDailyDialogue | null;
}

export interface CompanionXaiHighlights {
  horizon_label?: string;
  reference_price_date?: string | null;
  top_signals?: ExplainFeatureEntry[];
  memory_anchors?: ExplainAttentionPoint[];
  window?: { start: string | null; end: string | null; days: number } | null;
  notes?: string | null;
}

export interface CompanionState {
  character: string;
  mood: 'molten_bull' | 'patina_bear' | 'tempered_neutral' | string;
  stance: 'BULLISH' | 'BEARISH' | 'NEUTRAL' | string;
  energy: 'calm' | 'charged' | 'volatile' | string;
  confidence_band: 'high' | 'medium' | 'low' | string;
  headline_quote: string;
  xai_highlights?: CompanionXaiHighlights | null;
  cuprum_daily?: CuprumDailyDialogue | null;
}

export interface CommentaryLocalePayload {
  headline?: string | null;
  synthesis?: string | null;
  risks?: string[] | null;
  opportunities?: string[] | null;
  bias_warning?: string | null;
  cuprum_daily?: CuprumDailyDialogue | null;
}

export interface CommentaryResponse {
  symbol: string;
  commentary: string | null;
  error: string | null;
  generated_at: string | null;
  ai_stance?: 'BULLISH' | 'NEUTRAL' | 'BEARISH';
  generation_mode?: 'llm' | 'llm_repaired' | 'deterministic_fallback' | 'unavailable' | string;
  model_name?: string | null;
  fallback_reason?: string | null;
  sections?: CommentarySections | null;
  companion_state?: CompanionState | null;
  translations?: Partial<Record<'tr', CommentaryLocalePayload>> | null;
}

export interface TFTDailyForecast {
  day: number;
  forecast_date: string | null;
  daily_return: number;
  daily_log_return?: number;
  raw_daily_return?: number;
  raw_daily_log_return?: number;
  cumulative_return: number;
  cumulative_log_return?: number;
  price_median: number | null;
  price_q10: number | null;
  price_q25?: number | null;
  price_q75?: number | null;
  price_q90: number | null;
  price_q02: number | null;
  price_q98: number | null;
}

export interface TFTPrediction {
  predicted_return_median: number;
  predicted_return_q10: number;
  predicted_return_q90: number;
  predicted_price_median: number | null;
  predicted_price_q10: number | null;
  predicted_price_q90: number | null;
  confidence_band_96: [number | null, number | null];
  volatility_estimate: number;
  quantiles: Record<string, number>;
  quantiles_log?: Record<string, number>;
  weekly_return: number;
  weekly_log_return?: number;
  weekly_price: number | null;
  weekly_return_q10_raw?: number;
  weekly_return_q90_raw?: number;
  weekly_return_q10_calibrated?: number | null;
  weekly_return_q90_calibrated?: number | null;
  weekly_interval_calibration_adjustment?: number | null;
  weekly_interval_calibrated?: boolean;
  volatility_stress?: VolatilityStressBlock | null;
  tactical_5d?: Tactical5DScenarioBlock | null;
  model_diagnostics?: ModelDiagnosticsBlock | null;
  prediction_horizon_days: number;
  daily_forecasts: TFTDailyForecast[];
  /** Explicit contract: the close used as the basis for all returns/prices */
  reference_price?: number | null;
  reference_price_date?: string | null;
  return_basis?: string;
  raw_predicted_return_median?: number;
  anomaly_detected?: boolean;
  raw_quantiles?: Record<string, number>;
  quantile_crossing_detected?: boolean;
  quantile_crossing_rate?: number;
  median_sort_gap?: number;
  return_space?: string;
  /** Freshness metadata (added 2026-04). */
  baseline_staleness_days?: number;
  lazy_ingest_triggered?: boolean;
  instrument?: {
    symbol: string;
    /** "futures" | "spot" | "unknown" */
    kind: string;
    name: string;
    note?: string;
  };
}

export type TFTMetrics = {
  mae?: number;
  rmse?: number;
  mae_vs_naive_zero?: number;
  directional_accuracy?: number;
  weekly_directional_accuracy?: number;
  weekly_sample_count?: number;
  sharpe_ratio?: number;
  sortino_ratio?: number;
  variance_ratio?: number;
  pred_std?: number;
  actual_std?: number;
  tail_capture_rate?: number;
  weekly_sharpe_ratio?: number;
  weekly_sharpe_ratio_hac?: number;
  weekly_sortino_ratio?: number;
  weekly_magnitude_ratio?: number;
  weekly_raw_magnitude_ratio?: number;
  weekly_median_bound_applied_rate?: number;
  weekly_median_cap?: number;
  weekly_tail_capture_rate?: number;
  weekly_pi80_coverage?: number;
  weekly_pi80_width?: number;
  weekly_pi80_width_ratio?: number;
  weekly_pi96_coverage?: number;
  weekly_pi96_width?: number;
  weekly_pi96_width_ratio?: number;
  weekly_mae_vs_naive_zero?: number;
  weekly_pinball_loss?: number;
  weekly_pinball_skill_vs_empirical?: number;
  weekly_pred_positive_rate?: number;
  weekly_actual_positive_rate?: number;
  weekly_quantile_crossing_rate?: number;
  weekly_sorted_quantile_crossing_rate?: number;
  weekly_ordered_quantile_crossing_rate?: number;
  weekly_median_sort_gap_max?: number;
  quantile_crossing_rate?: number;
  median_sort_gap_max?: number;
  pi80_width?: number;
  pi96_width?: number;
};

export interface TFTModelMetadata {
  symbol: string;
  trained_at: string | null;
  checkpoint_path: string | null;
  config: Record<string, any>;
  metrics: TFTMetrics;
  quality_gate?: QualityGateResponse | null;
}

export interface TFTAnalysisResponse {
  symbol?: string;
  model_type?: string;
  model_state?: string;
  quality_state?: string;
  is_forecast_healthy?: boolean;
  message?: string;
  direction?: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  weekly_trend?: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  signal_state?: 'NO_EDGE' | 'SLIGHT_BULLISH' | 'STRONG_BULLISH' | 'SLIGHT_BEARISH' | 'STRONG_BEARISH' | string;
  has_directional_edge?: boolean;
  neutral_band_pct?: number;
  cone_skew_ratio?: number | null;
  cone_skew_label?: 'UPSIDE_SKEW' | 'DOWNSIDE_SKEW' | 'BALANCED' | string | null;
  primary_horizon?: string | null;
  primary_forecast_return?: number | null;
  primary_forecast_q10?: number | null;
  primary_forecast_q90?: number | null;
  reference_price_date?: string | null;
  t1_impulse?: string | null;
  t1_return?: number | null;
  weekly_forecast?: WeeklyForecastBlock | null;
  volatility_stress?: VolatilityStressBlock | null;
  tactical_5d?: Tactical5DScenarioBlock | null;
  model_diagnostics?: ModelDiagnosticsBlock | null;
  risk_level?: 'HIGH' | 'MEDIUM' | 'LOW';
  prediction?: TFTPrediction;
  model_metadata?: TFTModelMetadata | null;
  generated_at?: string;
  /** Where the payload came from. Added 2026-04 alongside daily TFT snapshot persistence. */
  source?: 'snapshot' | 'live';
  /** Only populated when `source === 'snapshot'` — when the worker persisted the row. */
  snapshot_generated_at?: string | null;
}

/** Five-session delta block attached to a top encoder feature (see backend `tft_explain.py`). */
export interface ExplainRecent {
  basis: string;
  kind: 'pct' | 'abs';
  last_value: number;
  change: number;
  change_pct: number | null;
  as_of: string | null;
}

export interface ExplainFeatureEntry {
  feature: string;
  weight: number;
  label: string;
  description: string;
  category: string;
  time_horizon: string;
  recent?: ExplainRecent;
}

export interface ExplainAttentionPoint {
  date: string | null;
  weight: number;
}

/** Payload of `GET /api/explain/{symbol}`; the endpoint 404s until a fresh snapshot carries one. */
export interface ExplainResponse {
  schema_version: number;
  symbol: string | null;
  reference_price_date: string | null;
  generated_at: string | null;
  run_id: string | null;
  model: { checkpoint: string | null; trained_at: string | null };
  horizon: { label: string; days: number };
  layout_hash: { encoder: string; decoder: string; static: string };
  variable_selection: {
    method: string;
    encoder: ExplainFeatureEntry[];
    decoder: ExplainFeatureEntry[];
    static: ExplainFeatureEntry[];
  };
  attention: {
    method: string;
    step: { kind: string; horizon_index: number };
    window: { start: string | null; end: string | null; days: number };
    top_days: ExplainAttentionPoint[];
    series: ExplainAttentionPoint[];
  };
  notes: string;
}

export interface ConsensusSignal {
  consensus_direction: string;
  confidence: string;
  position_scale: number;
  blended_return: number;
  xgb_return_raw: number;
  xgb_return_adjusted: number;
  tft_return: number;
  xgb_direction: number;
  tft_direction: number;
}

export interface QualityGateResponse {
  passed: boolean;
  reasons: string[];
  warnings: string[];
  metrics: Record<string, number>;
}

export interface TFTModelSummaryResponse {
  symbol: string;
  trained_at: string | null;
  checkpoint_path: string;
  config: Record<string, any>;
  metrics: TFTMetrics & Record<string, number | undefined>;
  variable_importance: Influencer[];
  /** How `variable_importance` was derived: `"vsn_encoder"`, `"mrmr"` or `null` when unknown. */
  variable_importance_method: string | null;
  quality_gate: QualityGateResponse | null;
}

export interface BacktestReportResponse {
  report_date: string;
  summary_metrics: Record<string, any>;
  window_metrics: Array<Record<string, any>>;
  theta_comparison: Record<string, any> | null;
  verdict: string | null;
}

// =============================================================================
// Long-Term Outlook types (mirror backend/long_term/schemas.py)
// =============================================================================

export type LongTermStance = 'BULLISH' | 'NEUTRAL' | 'BEARISH';
export type LongTermInstitutionalRating =
  | 'STRONG_OVERWEIGHT'
  | 'OVERWEIGHT'
  | 'NEUTRAL'
  | 'UNDERWEIGHT'
  | 'STRONG_UNDERWEIGHT';
export type LongTermHorizonKey = '20D' | '60D' | '120D';
export type LongTermPillarKey =
  | 'trend_structure'
  | 'usd_macro'
  | 'china_industrial_demand'
  | 'cross_asset_confirmation'
  | 'physical_positioning';

export interface LongTermPillarMetric {
  name: string;
  value?: number | null;
  formatted_value: string;
  signal: LongTermStance;
}

export interface LongTermMacroPillar {
  key: LongTermPillarKey;
  label: string;
  score: number;
  score_pct: number;
  stance: LongTermStance;
  summary: string;
  metrics: LongTermPillarMetric[];
}

export interface LongTermMacroScorecard {
  composite_score: number;
  composite_stance: LongTermStance;
  pillars: Record<string, LongTermMacroPillar>;
}

export interface LongTermDriverItem {
  feature: string;
  label: string;
  pillar: string;
  z_score: number;
  contribution_return: number;
  direction: LongTermStance;
}

export interface LongTermEnsembleComponents {
  macro_ridge_return: number;
  theta_damped_return: number;
  macro_ridge_weight: number;
  theta_weight: number;
  realized_vol_annualized: number;
  horizon_vol: number;
  cqr_q10_width: number;
  cqr_q90_width: number;
  catboost_return?: number | null;
  xgboost_return?: number | null;
  mlp_plr_return?: number | null;
  tree_weight?: number | null;
  mlp_weight?: number | null;
  shrinkage_alpha?: number | null;
  tabm_quantile_return?: number | null;
  tabm_weight?: number | null;
  lgbm_quantile_return?: number | null;
  lgbm_weight?: number | null;
  sign_magnitude_return?: number | null;
  sign_magnitude_weight?: number | null;
  cqr_applied?: boolean | null;
  consensus_agreement?: number | null;
  dispersion_scale?: number | null;
}

export interface LongTermHorizonForecast {
  horizon_key: LongTermHorizonKey;
  horizon_label: string;
  horizon_days: number;
  horizon_weeks: number;
  target_date?: string | null;
  reference_price: number;
  target_price_q50: number;
  expected_return: number;
  expected_return_pct: number;
  expected_log_return: number;
  price_q10: number;
  price_q25: number;
  price_q75: number;
  price_q90: number;
  return_q10: number;
  return_q25: number;
  return_q75: number;
  return_q90: number;
  stance: LongTermStance;
  institutional_rating?: LongTermInstitutionalRating | null;
  display_mode?: 'target_price' | 'regime_valuation' | null;
  valuation_regime?: 'UNDERVALUED' | 'FAIR_VALUE' | 'OVERVALUED' | null;
  asymmetry_ratio?: number | null;
  core_asymmetry_ratio?: number | null;
  invalidation_trigger?: string | null;
  prob_bullish: number;
  prob_neutral: number;
  prob_bearish: number;
  conviction: number;
  conviction_label: 'HIGH' | 'MEDIUM' | 'LOW';
  regime_threshold_pct: number;
  signal_active?: boolean | null;
  scenario_mid_return?: number | null;
  scenario_mid_price?: number | null;
  scenario_target_return?: number | null;
  scenario_target_price?: number | null;
  invalidation_return?: number | null;
  invalidation_price?: number | null;
  components: LongTermEnsembleComponents;
  key_drivers: LongTermDriverItem[];
}

export interface LongTermFoldMetrics {
  fold_index: number;
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  n_train: number;
  n_test: number;
  n_non_overlapping: number;
  directional_accuracy: number;
  non_overlapping_da: number;
  mae_vs_naive_zero: number;
  mae_vs_theta: number;
  sharpe_ratio: number;
  pi80_coverage: number;
  brier_score: number;
}

export interface LongTermValidationSummary {
  horizon_key: LongTermHorizonKey;
  horizon_weeks: number;
  purge_gap_weeks: number;
  annualisation: number;
  n_folds: number;
  n_purged_oos_samples: number;
  n_non_overlapping_samples: number;
  directional_accuracy: number;
  non_overlapping_da: number;
  mae_vs_naive_zero: number;
  mae_vs_theta: number;
  theta_directional_accuracy: number;
  sharpe_ratio: number;
  non_overlapping_sharpe: number;
  pi80_coverage: number;
  pi50_coverage: number;
  pinball_loss_mean: number;
  pinball_skill_vs_empirical: number;
  brier_score: number;
  regime_accuracy: number;
  quantile_crossing_rate: number;
  sized_sharpe_ratio?: number | null;
  magnitude_ratio?: number | null;
  pearson_r?: number | null;
  madl_skill?: number | null;
  direction_magnitude_score?: number | null;
  crps_skill?: number | null;
  winkler_skill?: number | null;
  cc_p_value?: number | null;
  mz_beta?: number | null;
  pt_p_value?: number | null;
  cw_p_value?: number | null;
  balanced_da?: number | null;
  delta_cer_bps?: number | null;
  dsr?: number | null;
  ccc?: number | null;
  high_conviction_da?: number | null;
  consensus_active_da?: number | null;
  consensus_active_coverage?: number | null;
  real_hit_40?: number | null;
  big_real_hit_40?: number | null;
  tiny_false_hit_rate?: number | null;
  r2_zero?: number | null;
  scenario_rh40?: number | null;
  scenario_profit_factor?: number | null;
  quality_gate_passed?: boolean | null;
  quality_gate_score?: number | null;
  quality_gate_reasons?: string[];
  quality_gate_warnings?: string[];
  folds: LongTermFoldMetrics[];
}

export interface LongTermDataWindow {
  start_date?: string | null;
  end_date?: string | null;
  weekly_bars: number;
  years_covered: number;
  fred_macro_enabled: boolean;
  physical_data_enabled?: boolean;
  cot_positioning_enabled?: boolean;
  symbols_used: string[];
}

export interface LongTermOutlookResponse {
  status: 'ok' | 'unavailable';
  symbol: string;
  as_of_date?: string | null;
  generated_at?: string | null;
  model_version?: string | null;
  source: 'snapshot' | 'unavailable';
  current_price?: number | null;
  available_horizons: string[];
  default_horizon: string;
  data_window?: LongTermDataWindow | null;
  horizons: Record<string, LongTermHorizonForecast>;
  macro_scorecard?: LongTermMacroScorecard | null;
  validation: Record<string, LongTermValidationSummary>;
  message?: string | null;
}

// =============================================================================
// News Intelligence types (mirror backend/app/schemas.py)
// =============================================================================

export type NewsLabel = 'BULLISH' | 'BEARISH' | 'NEUTRAL';

export interface NewsFinbertProbs {
  pos: number;
  neu: number;
  neg: number;
}

export interface NewsSentimentBlock {
  label: NewsLabel | string | null;
  final_score: number | null;
  impact_score_llm: number | null;
  confidence: number | null;
  relevance: number | null;
  event_type: string | null;
  finbert: NewsFinbertProbs | null;
  reasoning: string | null;
  scored_at: string | null;
  scoring_mode: 'llm' | 'deterministic_fallback' | string | null;
  model_name: string | null;
  fallback_reason: string | null;
}

export interface NewsItemTranslation {
  title?: string | null;
  description?: string | null;
  reasoning?: string | null;
}

export interface NewsItem {
  id: number;
  raw_id: number | null;
  title: string;
  description: string | null;
  url: string | null;
  /** Ingestion channel: "google_news" | "newsapi" */
  channel: string;
  /** Original publisher (Reuters, Mining.com, ...) extracted from raw payload. */
  publisher: string | null;
  source_feed: string | null;
  published_at: string | null;
  fetched_at: string | null;
  language: string | null;
  sentiment: NewsSentimentBlock | null;
  translations?: Record<string, NewsItemTranslation> | null;
}

export interface NewsFeedFilters {
  limit?: number;
  offset?: number;
  since_hours?: number;
  label?: 'all' | NewsLabel;
  event_type?: string;
  min_relevance?: number;
  channel?: 'all' | 'google_news' | 'newsapi' | string;
  publisher?: string;
  search?: string;
  as_of?: string;
}

export interface NewsListResponse {
  items: NewsItem[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
  generated_at: string;
  as_of: string;
  data_as_of: string | null;
  filters: Record<string, unknown>;
}

export interface NewsTopPublisher {
  publisher: string;
  count: number;
  avg_final_score: number;
}

export interface NewsStatsResponse {
  window_hours: number;
  total_articles: number;
  scored_articles: number;
  label_distribution: Record<string, number>;
  event_type_distribution: Record<string, number>;
  channel_distribution: Record<string, number>;
  top_publishers: NewsTopPublisher[];
  avg_final_score: number | null;
  avg_confidence: number | null;
  avg_relevance: number | null;
  generated_at: string;
}
