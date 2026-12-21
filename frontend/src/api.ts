import axios from 'axios';
import type {
  AnalysisReport,
  BacktestReportResponse,
  ConsensusSignal,
  HistoryResponse,
  HealthResponse,
  CommentaryResponse,
  LongTermOutlookResponse,
  TFTAnalysisResponse,
  TFTModelSummaryResponse,
  ExplainResponse,
  NewsFeedFilters,
  NewsItem,
  NewsListResponse,
  NewsStatsResponse,
} from './types';
import { DEFAULT_COPPER_SYMBOL } from './config/instruments';

// Base URL for API calls
// In production (Vercel), use VITE_API_URL env var pointing to Hugging Face backend
// In development, uses Vite proxy to localhost:8000
const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 90000, // 90 seconds - HF Space cold start can take a while
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor for logging
api.interceptors.request.use(
  (config) => {
    console.debug(`[API] ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor for error handling
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error.response?.status;
    const message = error.response?.data?.detail || error.message;

    console.error(`[API Error] ${status}: ${message}`);

    // Create a more user-friendly error
    const userError = new Error(
      status === 503
        ? 'Pipeline is currently running. Please try again in a few minutes.'
        : status === 404
          ? 'Data not available. Please run the pipeline first (make seed && make train).'
          : `API Error: ${message}`
    );

    return Promise.reject(userError);
  }
);

/**
 * Fetch current analysis report
 */
export async function fetchAnalysis(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<AnalysisReport> {
  const response = await api.get<AnalysisReport>('/analysis', {
    params: { symbol },
  });
  return response.data;
}

/**
 * Fetch historical price and sentiment data
 */
export async function fetchHistory(
  symbol: string = DEFAULT_COPPER_SYMBOL,
  days: number = 180
): Promise<HistoryResponse> {
  const response = await api.get<HistoryResponse>('/history', {
    params: { symbol, days },
  });
  return response.data;
}

/**
 * Health check
 */
export async function fetchHealth(): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>('/health');
  return response.data;
}

/**
 * Fetch AI-generated market commentary
 */
export async function fetchCommentary(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<CommentaryResponse> {
  const response = await api.get<CommentaryResponse>('/commentary', {
    params: { symbol },
  });
  return response.data;
}

/**
 * Market prices response type
 */
export interface MarketPricesResponse {
  symbols: Record<string, {
    price: number | null;
    change: number | null;
    date: string | null;
  }>;
}

/**
 * Fetch market prices for all tracked symbols
 */
export async function fetchMarketPrices(): Promise<MarketPricesResponse> {
  const response = await api.get<MarketPricesResponse>('/market-prices');
  return response.data;
}

/**
 * Fetch TFT-ASRO deep learning analysis
 */
export async function fetchTFTAnalysis(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<TFTAnalysisResponse> {
  const response = await api.get<TFTAnalysisResponse>(`/analysis/tft/${symbol}`);
  return response.data;
}

/**
 * Fetch the per-forecast TFT-ASRO model focus explanation.
 * 404 means "no fresh snapshot/explanation yet" and resolves to `null` instead of an error.
 */
export async function fetchExplain(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<ExplainResponse | null> {
  const response = await api.get<ExplainResponse | null>(`/explain/${encodeURIComponent(symbol)}`, {
    validateStatus: (status) => status === 200 || status === 404,
  });
  return response.status === 404 ? null : response.data;
}

export interface CuprumExplainDateResponse {
  symbol: string;
  date: string;
  locale: 'en' | 'tr' | string;
  note: string;
  source: 'precomputed' | 'db_cache' | 'llm' | 'deterministic_fallback' | string;
  cached: boolean;
  price_return_1d_pct: number | null;
  price_return_5d_pct?: number | null;
  headline_count: number;
  model_name: string | null;
  rate_limited: boolean;
}

/**
 * Cache-first historical session note for Cuprum Recent Memory (`memory:YYYY-MM-DD`).
 */
export async function fetchCuprumExplainDate(
  date: string,
  locale: 'en' | 'tr',
  symbol: string = DEFAULT_COPPER_SYMBOL,
  signal?: AbortSignal,
): Promise<CuprumExplainDateResponse> {
  const response = await api.get<CuprumExplainDateResponse>('/cuprum/explain-date', {
    params: { date, locale, symbol },
    signal,
  });
  return response.data;
}

export default api;

/**
 * Live price response type (canonical Yahoo/COMEX futures)
 */
export interface LivePriceResponse {
  symbol: string;
  price: number | null;
  error: string | null;
}

/**
 * Fetch current canonical copper futures price.
 */
export async function fetchLivePrice(): Promise<LivePriceResponse> {
  const response = await api.get<LivePriceResponse>('/live-price');
  return response.data;
}

/**
 * Fetch Consensus Signal
 */
export async function fetchConsensusSignal(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<ConsensusSignal> {
  const response = await api.get<ConsensusSignal>('/analysis/consensus', { params: { symbol } });
  return response.data;
}

/**
 * Fetch TFT Model Summary
 */
export async function fetchTftModelSummary(symbol: string = DEFAULT_COPPER_SYMBOL): Promise<TFTModelSummaryResponse> {
  const response = await api.get<TFTModelSummaryResponse>('/models/tft/summary', { params: { symbol } });
  return response.data;
}

/**
 * Fetch Latest Backtest Report
 */
export async function fetchLatestBacktest(): Promise<BacktestReportResponse> {
  const response = await api.get<BacktestReportResponse>('/models/tft/backtest/latest');
  return response.data;
}

/**
 * Fetch snapshot-only Long-Term Copper Outlook (1M / 20D and 1Q / 60D)
 */
export async function fetchLongTermOutlook(
  symbol: string = DEFAULT_COPPER_SYMBOL,
): Promise<LongTermOutlookResponse> {
  const response = await api.get<LongTermOutlookResponse>(
    `/outlook/long-term/${encodeURIComponent(symbol)}`,
  );
  return response.data;
}

/** Fetch the project taxonomy or the dynamic sector/industry heatmap. */
export async function fetchMarketHeatmap(view: 'market' | 'themes' = 'market'): Promise<any> {
  if (typeof document !== 'undefined') {
    const root = document.documentElement;
    root.dataset.heatmapRequestCount = String(Number(root.dataset.heatmapRequestCount || 0) + 1);
  }
  const response = await api.get('/market-heatmap', { params: { view } });
  return response.data;
}

export interface HeatmapContextNewsItem {
  id: number;
  title: string;
  summary: string | null;
  url: string | null;
  publisher: string | null;
  publishedAt: string | null;
  sentiment: string | null;
  translations?: Record<string, {
    title?: string | null;
    description?: string | null;
    reasoning?: string | null;
  }> | null;
}

export interface HeatmapCategoryContext {
  categoryId: string;
  categoryName: string;
  symbolCount: number;
  news: HeatmapContextNewsItem | null;
  stockNews?: Record<string, HeatmapContextNewsItem>;
}

export async function fetchHeatmapCategoryContext(
  categoryId: string,
  view: 'market' | 'themes' = 'market',
): Promise<HeatmapCategoryContext> {
  const response = await api.get<HeatmapCategoryContext>('/market-heatmap/context', {
    params: { category_id: categoryId, view },
  });
  return response.data;
}

/**
 * Sentiment summary types — match the `/api/sentiment/summary` contract.
 */
export interface SentimentSummaryComponents {
  llm_impact_avg: number | null;
  finbert_pn_avg: number | null;
  rule_sign_avg: number | null;
  avg_confidence: number | null;
  avg_relevance: number | null;
  sample_size: number;
}

export interface SentimentTrendPoint {
  date: string | null;
  index: number;
  news_count: number;
}

export interface SentimentRecentArticle {
  title: string;
  source: string | null;
  url: string | null;
  published_at: string | null;
  sentiment: {
    label: string | null;
    final_score: number | null;
    relevance: number | null;
    confidence: number | null;
    event_type: string | null;
  } | null;
}

export interface CatalystHeadline {
  title: string;
  publisher: string;
  published_at: string;
  impact_score: number;
  url?: string | null;
}

export interface CatalystCluster {
  event_type: string;
  label: string;
  direction: 'BULLISH' | 'BEARISH' | string;
  article_count_72h: number;
  article_count_24h: number;
  distinct_sources: number;
  avg_impact: number;
  max_abs_impact: number;
  avg_relevance: number;
  avg_confidence: number;
  severity_score: number;
  corroborated: boolean;
  latest_published_at: string;
  top_headlines: CatalystHeadline[];
}

export interface CatalystRadar {
  status: 'QUIET' | 'WATCH' | 'CATALYST_ACTIVE' | string;
  cone_override_warning: boolean;
  cone_warning_message?: string | null;
  dominant_cluster?: CatalystCluster | null;
  active_clusters: CatalystCluster[];
  net_shock_balance?: number;
  window_hours: number;
  active_window_hours: number;
  total_high_impact_articles: number;
  generated_at: string;
  narrative_shock_score?: number | null;
  publisher_burst_z?: number | null;
  sentiment_dispersion?: number | null;
  sentiment_dispersion_z?: number | null;
  supply_share_z?: number | null;
  volatility_risk_tier?: 'NORMAL' | 'ELEVATED' | 'HIGH' | string;
  headline_regime?:
    | 'QUIET'
    | 'NARRATIVE_SHIFT'
    | 'CORROBORATED_CATALYST'
    | 'EXOGENOUS_BEAR_SHOCK'
    | 'CROWDED_BULL_EXHAUSTION'
    | string;
  exhaustion_warning?: boolean;
  exhaustion_message?: string | null;
}

export interface SentimentSummary {
  index: number;
  label: 'Bullish' | 'Bearish' | 'Neutral';
  source: 'daily_v2' | 'rolling_v2' | 'legacy_v1' | 'none';
  components: SentimentSummaryComponents;
  trend: SentimentTrendPoint[];
  recent_articles: SentimentRecentArticle[];
  data_freshness: {
    newest: string | null;
    oldest: string | null;
    age_hours: number | null;
    article_count_24h: number;
    window_start?: string | null;
    window_days?: number;
    article_count_window?: number;
  };
  catalyst_radar?: CatalystRadar | null;
  signal_context?: {
    sentiment_momentum_5d?: number;
    crowding_regime?: string;
    contrarian_caution?: boolean;
    copper_articles_window?: number;
  } | null;
  generated_at: string;
}

/**
 * Fetch stable sentiment summary (no LLM on hot path).
 */
export async function fetchSentimentSummary(days = 7, recentLimit = 6): Promise<SentimentSummary> {
  const response = await api.get<SentimentSummary>('/sentiment/summary', {
    params: { days, recent_limit: recentLimit },
  });
  return response.data;
}

// =============================================================================
// News Intelligence feed (mirrors /api/news endpoints)
// =============================================================================

function toNewsParams(filters: NewsFeedFilters = {}): Record<string, string | number> {
  const params: Record<string, string | number> = {
    limit: filters.limit ?? 20,
    offset: filters.offset ?? 0,
    since_hours: filters.since_hours ?? 168,
    label: filters.label ?? 'all',
    event_type: filters.event_type ?? 'all',
    min_relevance: filters.min_relevance ?? 0,
    channel: filters.channel ?? 'all',
  };
  if (filters.publisher && filters.publisher.trim()) {
    params.publisher = filters.publisher.trim();
  }
  if (filters.search && filters.search.trim()) {
    params.search = filters.search.trim();
  }
  if (filters.as_of) {
    params.as_of = filters.as_of;
  }
  return params;
}

function toNewsStatsParams(filters: NewsFeedFilters = {}): Record<string, string | number> {
  const params: Record<string, string | number> = {
    since_hours: filters.since_hours ?? 168,
    label: filters.label ?? 'all',
    event_type: filters.event_type ?? 'all',
    min_relevance: filters.min_relevance ?? 0,
    channel: filters.channel ?? 'all',
  };
  if (filters.publisher && filters.publisher.trim()) {
    params.publisher = filters.publisher.trim();
  }
  if (filters.search && filters.search.trim()) {
    params.search = filters.search.trim();
  }
  return params;
}

/**
 * Fetch the paginated news feed. Backend caches at 60s TTL.
 */
export async function fetchNews(filters: NewsFeedFilters = {}): Promise<NewsListResponse> {
  const response = await api.get<NewsListResponse>('/news', { params: toNewsParams(filters) });
  return response.data;
}

/**
 * Fetch a single article with full sentiment detail.
 */
export async function fetchNewsById(processedId: number): Promise<NewsItem> {
  const response = await api.get<NewsItem>(`/news/${processedId}`);
  return response.data;
}

/**
 * Fetch aggregate stats used by the NewsIntelligencePanel header.
 */
export async function fetchNewsStats(filters: NewsFeedFilters = {}): Promise<NewsStatsResponse> {
  const response = await api.get<NewsStatsResponse>('/news/stats', {
    params: toNewsStatsParams(filters),
  });
  return response.data;
}

