import {
  Suspense,
  lazy,
  startTransition,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from 'react';
import { useLocation, useOutletContext, useSearchParams } from 'react-router-dom';
import { QueryClientContext } from '@tanstack/react-query';
import { AlertTriangle } from 'lucide-react';
import { PriceForecastChart } from '../features/forecast/PriceForecastChart';
import { MapSkeleton, OverviewSkeleton } from '../components/skeletons/OverviewSkeleton';
import { DeskCommandBar } from '../features/dashboard/DeskCommandBar';
import { Tactical5DTicket } from '../features/dashboard/Tactical5DTicket';
import { ResearchBriefPanel, type DeskPulseItem } from '../features/dashboard/ResearchBriefPanel';
import { localizeFeatureLabel, localizeSentimentLabel } from '../i18n/domain';
import { quoteComparison } from '../utils/quote';
import { usePreferences } from '../contexts/PreferencesContext';
import { useCuprumFeed } from '../contexts/CuprumContext';
import { playObservatoryChime } from '../utils/cosmicVision';
import {
  DESK_COMMAND_EVENT,
  type DeskCommandDetail,
  type DeskTabKey,
} from '../features/dashboard/deskCommands';
import {
  fetchHistory,
  fetchCommentary,
  fetchTFTAnalysis,
  fetchExplain,
  fetchLivePrice,
} from '../api';
import { COPPER_INSTRUMENT, DEFAULT_COPPER_SYMBOL } from '../config/instruments';
import type {
  HistoryResponse,
  CommentaryResponse,
  TFTAnalysisResponse,
  ExplainResponse,
} from '../types';
import {
  useSentimentSummary,
  useTftModelSummary,
} from '../hooks/useQueries';
import '../App.css';

// Lazy-load secondary tab intelligence panels so initial 5D Desk bundle stays lean
const HeatmapPanel = lazy(() =>
  import('../features/heatmap/HeatmapPanel').then((m) => ({ default: m.HeatmapPanel })),
);
const NewsIntelligencePanel = lazy(() =>
  import('../features/news/NewsIntelligencePanel').then((m) => ({ default: m.NewsIntelligencePanel })),
);
const ModelFocusPanel = lazy(() =>
  import('../components/ModelFocusPanel').then((m) => ({ default: m.ModelFocusPanel })),
);
const LongTermOutlookPanel = lazy(() =>
  import('../features/forecast/LongTermOutlookPanel').then((m) => ({ default: m.ConnectedLongTermOutlookPanel })),
);

const VALID_TABS = new Set<DeskTabKey>(['desk', 'macro', 'news', 'map']);

function resolveTabFromHash(hash: string): DeskTabKey | null {
  const clean = hash.replace(/^#/, '').toLowerCase();
  if (!clean) return null;
  if (clean === 'long-term-outlook' || clean === 'neural-analysis' || clean === 'tft-focus') return 'macro';
  if (clean === 'news-intelligence') return 'news';
  if (clean === 'market-map') return 'map';
  if (clean === 'price-forecast' || clean === 'weekly-outlook' || clean === 'research-brief' || clean === 'model-reliability') {
    return 'desk';
  }
  return null;
}

function resolveTabFromLens(lens: string): DeskTabKey {
  if (lens === 'long-term' || lens === 'xai') return 'macro';
  if (lens === 'news') return 'news';
  if (lens === 'map') return 'map';
  return 'desk';
}

function parseTabParam(raw: string | null): DeskTabKey | null {
  if (!raw) return null;
  const norm = raw.toLowerCase() as DeskTabKey;
  return VALID_TABS.has(norm) ? norm : null;
}

function settle<T>(
  res: PromiseSettledResult<T | null>,
  setter: Dispatch<SetStateAction<T | null>>,
  label: string,
  silent: boolean,
  errs: Record<string, string>,
) {
  if (res.status === 'fulfilled') setter((prev) => (isSamePayload(prev, res.value) ? prev : res.value));
  else {
    if (!silent) setter(null);
    errs[label] = String(res.reason);
  }
}

// O(1) structural/timestamp/boundary equality to avoid JSON.stringify on polls.
function isSamePayload(previous: unknown, next: unknown): boolean {
  if (previous === next) return true;
  if (!previous || !next || typeof previous !== 'object' || typeof next !== 'object') return false;
  const a = previous as Record<string, any>;
  const b = next as Record<string, any>;
  if (
    a.generated_at !== b.generated_at ||
    a.reference_price_date !== b.reference_price_date ||
    a.current_price !== b.current_price ||
    a.predicted_return !== b.predicted_return ||
    a.primary_forecast_return !== b.primary_forecast_return ||
    a.signal_state !== b.signal_state ||
    a.volatility_stress?.regime !== b.volatility_stress?.regime ||
    a.quality_state !== b.quality_state ||
    a.model_state !== b.model_state ||
    a.notes !== b.notes
  ) return false;
  const al = Array.isArray(a.data) ? a.data : null;
  const bl = Array.isArray(b.data) ? b.data : null;
  if (al?.length !== bl?.length || (al?.length && bl && (al[0]?.date !== bl[0]?.date || al[al.length - 1]?.date !== bl[bl.length - 1]?.date || al[al.length - 1]?.price !== bl[bl.length - 1]?.price))) return false;
  if (a.top_influencers?.length !== b.top_influencers?.length || a.top_influencers?.[0]?.feature !== b.top_influencers?.[0]?.feature || a.top_influencers?.[0]?.importance !== b.top_influencers?.[0]?.importance) return false;
  if (a.prediction?.weekly_return !== b.prediction?.weekly_return || a.prediction?.daily_forecasts?.length !== b.prediction?.daily_forecasts?.length) return false;
  return a.attention?.series?.length === b.attention?.series?.length && a.variable_selection?.encoder?.length === b.variable_selection?.encoder?.length;
}

export type DeferredPanelKey = 'companion' | 'news' | 'map';
export type DeferredPanelsState = Record<DeferredPanelKey, boolean>;
export type DeferredPanelsEvent =
  | { type: 'reveal'; key: DeferredPanelKey }
  | { type: 'reveal-all' };

export const INITIAL_DEFERRED_PANELS_STATE: DeferredPanelsState = {
  companion: false,
  news: false,
  map: false,
};

export function advanceDeferredPanels(
  state: DeferredPanelsState,
  event: DeferredPanelsEvent,
): DeferredPanelsState {
  switch (event.type) {
    case 'reveal':
      if (state[event.key]) return state;
      return { ...state, [event.key]: true };
    case 'reveal-all':
      if (state.companion && state.news && state.map) return state;
      return { companion: true, news: true, map: true };
  }
}

interface ShellOutletContext {
  openPalette?: () => void;
}

export const OverviewPage = () => {
  const { readyLocale, t, fmt } = usePreferences();
  const queryClient = useContext(QueryClientContext);
  const outletCtx = useOutletContext<ShellOutletContext | null>() ?? null;
  const location = useLocation();
  const [searchParams, setSearchParams] = useSearchParams();

  const activeTab: DeskTabKey = useMemo(() => {
    return parseTabParam(searchParams.get('tab')) ?? resolveTabFromHash(location.hash) ?? 'desk';
  }, [location.hash, searchParams]);

  const [isRefreshing, setIsRefreshing] = useState(false);
  const coreInFlight = useRef(false);
  const enrichInFlight = useRef(false);
  const busyCount = useRef(0);
  const [commentaryLoading, setCommentaryLoading] = useState(false);
  const [tftAnalysis, setTftAnalysis] = useState<TFTAnalysisResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [commentary, setCommentary] = useState<CommentaryResponse | null>(null);
  const [isInitialLoad, setIsInitialLoad] = useState(true);
  const [loadErrors, setLoadErrors] = useState<Record<string, string>>({});
  const [livePrice, setLivePrice] = useState<number | null>(null);
  const [lastLiveUpdateAt, setLastLiveUpdateAt] = useState<Date | null>(null);
  const sentimentSummary = useSentimentSummary(7, 6);
  const tftSummary = useTftModelSummary(DEFAULT_COPPER_SYMBOL);

  const setBusy = useCallback((delta: 1 | -1) => {
    busyCount.current = Math.max(0, busyCount.current + delta);
    setIsRefreshing(busyCount.current > 0);
  }, []);

  const loadCore = useCallback(async (silent = false) => {
    if (coreInFlight.current) return;
    coreInFlight.current = true;
    setBusy(1);
    try {
      const [h, t] = await Promise.allSettled([
        fetchHistory(DEFAULT_COPPER_SYMBOL, 180),
        fetchTFTAnalysis(DEFAULT_COPPER_SYMBOL),
      ]);
      const errs: Record<string, string> = {};
      settle(h, setHistory, 'history', silent, errs);
      settle(t, setTftAnalysis, 'forecast', silent, errs);
      setLoadErrors(({ history: _h, forecast: _t, ...rest }) => ({ ...rest, ...errs }));
      setIsInitialLoad(false);
    } finally {
      setBusy(-1);
      coreInFlight.current = false;
    }
  }, [setBusy]);

  const loadEnrichment = useCallback(async (silent = false) => {
    if (enrichInFlight.current) return;
    enrichInFlight.current = true;
    setBusy(1);
    try {
      const [e] = await Promise.allSettled([
        fetchExplain(DEFAULT_COPPER_SYMBOL),
      ]);
      const errs: Record<string, string> = {};
      settle(e, setExplain, 'explain', silent, errs);
      setLoadErrors(({ explain: _e, ...rest }) => ({ ...rest, ...errs }));
    } finally {
      setBusy(-1);
      enrichInFlight.current = false;
    }
  }, [setBusy]);

  const loadCommentary = useCallback(async () => {
    setCommentaryLoading(true);
    try {
      const data = await fetchCommentary(DEFAULT_COPPER_SYMBOL);
      setCommentary(data);
      setLoadErrors((previous) => {
        const next = { ...previous };
        delete next.commentary;
        return next;
      });
    } catch (err) {
      setCommentary(null);
      setLoadErrors((previous) => ({ ...previous, commentary: String(err) }));
    } finally {
      setCommentaryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCore(false);
    void loadEnrichment(false);
  }, [loadCore, loadEnrichment]);

  useEffect(() => {
    const coreInterval = window.setInterval(() => {
      if (!document.hidden) void loadCore(true);
    }, 60000);
    const enrichmentInterval = window.setInterval(() => {
      if (!document.hidden) void loadEnrichment(true);
    }, 300000);
    return () => {
      window.clearInterval(coreInterval);
      window.clearInterval(enrichmentInterval);
    };
  }, [loadCore, loadEnrichment]);

  // Live price snapshot polling
  useEffect(() => {
    const fetchSnapshot = async () => {
      try {
        const payload = await fetchLivePrice();
        if (typeof payload.price === 'number' && Number.isFinite(payload.price)) {
          setLivePrice(payload.price);
          setLastLiveUpdateAt(new Date());
        }
      } catch {
        // Best-effort polling.
      }
    };

    void fetchSnapshot();
    const id = window.setInterval(() => void fetchSnapshot(), 120000);
    return () => {
      window.clearInterval(id);
    };
  }, []);

  useEffect(() => {
    void loadCommentary();
  }, [loadCommentary]);

  const handleTabChange = useCallback((nextTab: DeskTabKey) => {
    void playObservatoryChime({ volume: 0.28 });
    startTransition(() => {
      setSearchParams((prev) => {
        const next = new URLSearchParams(prev);
        if (nextTab === 'desk') next.delete('tab');
        else next.set('tab', nextTab);
        return next;
      }, { replace: true });
    });
  }, [setSearchParams]);

  const handleManualRefresh = useCallback(() => {
    void playObservatoryChime({ volume: 0.35 });
    void loadCore(true);
    void loadEnrichment(true);
    void loadCommentary();
    if (queryClient) {
      void queryClient.invalidateQueries();
    }
  }, [loadCommentary, loadCore, loadEnrichment, queryClient]);

  const handleOpenPalette = useCallback(() => {
    if (outletCtx?.openPalette) {
      outletCtx.openPalette();
      return;
    }
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '/' }));
  }, [outletCtx]);

  // Listen to global DeskCommandPalette actions
  useEffect(() => {
    const onCommand = (event: Event) => {
      const detail = (event as CustomEvent<DeskCommandDetail>).detail;
      if (!detail) return;
      if (detail.type === 'tab' && VALID_TABS.has(detail.value)) {
        handleTabChange(detail.value);
      } else if (detail.type === 'lens') {
        handleTabChange(resolveTabFromLens(detail.value));
      } else if (detail.type === 'refresh') {
        handleManualRefresh();
      } else if ((detail.type === 'window' || detail.type === 'chart-data') && activeTab !== 'desk') {
        handleTabChange('desk');
      }
    };
    window.addEventListener(DESK_COMMAND_EVENT, onCommand);
    return () => window.removeEventListener(DESK_COMMAND_EVENT, onCommand);
  }, [activeTab, handleManualRefresh, handleTabChange]);

  const latestHistoryPrice = useMemo(() => {
    const rows = history?.data;
    if (!rows?.length) return null;
    for (let index = rows.length - 1; index >= 0; index -= 1) {
      if (rows[index].price != null) return rows[index].price;
    }
    return null;
  }, [history]);

  const quotePrice = livePrice ?? latestHistoryPrice;
  const quoteChange = quoteComparison(livePrice, latestHistoryPrice);

  const tftReturn = tftAnalysis?.primary_forecast_return
    ?? tftAnalysis?.weekly_forecast?.expected_return
    ?? tftAnalysis?.prediction?.weekly_return
    ?? null;
  const tftWeeklyQ10 = tftAnalysis?.primary_forecast_q10
    ?? tftAnalysis?.weekly_forecast?.q10_return
    ?? tftAnalysis?.prediction?.weekly_return_q10_calibrated
    ?? null;
  const tftWeeklyQ90 = tftAnalysis?.primary_forecast_q90
    ?? tftAnalysis?.weekly_forecast?.q90_return
    ?? tftAnalysis?.prediction?.weekly_return_q90_calibrated
    ?? null;
  const tftDegraded = !!tftAnalysis && (
    tftAnalysis.quality_state === 'degraded' ||
    tftAnalysis.model_state === 'retrain_required' ||
    tftAnalysis.is_forecast_healthy === false
  );
  const tftDegradedMessage = tftAnalysis?.message
    ? (readyLocale === 'tr' && /TFT weekly forecast is unavailable/i.test(tftAnalysis.message)
      ? t('overview.degradedDefault')
      : tftAnalysis.message)
    : t('overview.degradedDefault');
  const tftMetrics = tftAnalysis?.model_metadata?.metrics;
  const mergedTftMetrics = useMemo(() => {
    if (!tftMetrics && !tftSummary.data?.metrics) return undefined;
    return {
      ...(tftMetrics ?? {}),
      ...(tftSummary.data?.metrics ?? {}),
    };
  }, [tftMetrics, tftSummary.data?.metrics]);
  const tftQualityGate = tftSummary.data?.quality_gate ?? tftAnalysis?.model_metadata?.quality_gate ?? null;
  const tftDirection = tftAnalysis?.direction;
  const weeklyNeutralBand = (
    tftAnalysis?.weekly_forecast?.neutral_band_pct
    ?? tftAnalysis?.neutral_band_pct
    ?? 0.3
  ) / 100;
  const tactical5d = tftAnalysis?.tactical_5d ?? tftAnalysis?.weekly_forecast?.tactical_5d ?? tftAnalysis?.prediction?.tactical_5d ?? null;
  const tacticalStance = tactical5d?.stance?.toUpperCase() ?? '';
  const tacticalEnabled = Boolean(tactical5d?.enabled);
  const tacticalActive = Boolean(tacticalEnabled && tactical5d?.signal_active && (tacticalStance === 'BULLISH' || tacticalStance === 'BEARISH'));
  const tftSignalDir: 'BULLISH' | 'BEARISH' | 'NEUTRAL' | null = (() => {
    if (tftReturn === null) return null;
    if (tacticalEnabled) {
      return tacticalActive ? (tacticalStance as 'BULLISH' | 'BEARISH') : 'NEUTRAL';
    }
    if (
      tftAnalysis?.has_directional_edge === false ||
      tftAnalysis?.weekly_forecast?.has_directional_edge === false ||
      tftDirection === 'NEUTRAL' ||
      Math.abs(tftReturn) < weeklyNeutralBand
    ) {
      return 'NEUTRAL';
    }
    return tftReturn > 0 ? 'BULLISH' : 'BEARISH';
  })();
  const rawSignalState = (tftAnalysis?.signal_state ?? tftAnalysis?.weekly_forecast?.signal_state)?.toUpperCase();
  const tftSignalState: 'NO_EDGE' | 'SLIGHT_BULLISH' | 'STRONG_BULLISH' | 'SLIGHT_BEARISH' | 'STRONG_BEARISH' | null = (() => {
    if (tftReturn === null) return null;
    if (tftSignalDir === 'NEUTRAL') return 'NO_EDGE';
    if (
      rawSignalState === 'STRONG_BULLISH' ||
      rawSignalState === 'SLIGHT_BULLISH' ||
      rawSignalState === 'STRONG_BEARISH' ||
      rawSignalState === 'SLIGHT_BEARISH'
    ) {
      return rawSignalState;
    }
    const strongBand = 0.0085;
    if (tftSignalDir === 'BULLISH') return Math.abs(tftReturn) >= strongBand ? 'STRONG_BULLISH' : 'SLIGHT_BULLISH';
    if (tftSignalDir === 'BEARISH') return Math.abs(tftReturn) >= strongBand ? 'STRONG_BEARISH' : 'SLIGHT_BEARISH';
    return 'NO_EDGE';
  })();
  const tftSignalLabel =
    tftSignalState === 'STRONG_BULLISH'
      ? t('overview.signalStrongBull')
      : tftSignalState === 'SLIGHT_BULLISH'
        ? t('overview.signalSlightBull')
        : tftSignalState === 'STRONG_BEARISH'
          ? t('overview.signalStrongBear')
          : tftSignalState === 'SLIGHT_BEARISH'
            ? t('overview.signalSlightBear')
            : tftSignalState === 'NO_EDGE'
              ? t('overview.signalNoEdge')
              : t('common.unavailable');
  const tftBiasHeadline = tacticalEnabled && tftReturn !== null
    ? tacticalActive && tacticalStance === 'BULLISH'
      ? t('ticket.biasBullishSetup')
      : tacticalActive && tacticalStance === 'BEARISH'
        ? t('ticket.biasBearishSetup')
        : t('ticket.biasHoldZone')
    : tftSignalState === 'STRONG_BULLISH'
      ? t('ticket.biasBullish')
      : tftSignalState === 'SLIGHT_BULLISH'
        ? t('ticket.biasBullishTilt')
        : tftSignalState === 'STRONG_BEARISH'
          ? t('ticket.biasBearish')
          : tftSignalState === 'SLIGHT_BEARISH'
            ? t('ticket.biasBearishTilt')
            : tftSignalState === 'NO_EDGE'
              ? t('ticket.biasRangeBound')
              : '—';
  const tftReferencePrice = tftAnalysis?.prediction?.reference_price;
  const tftReferenceDate = tftAnalysis?.prediction?.reference_price_date ?? tftAnalysis?.reference_price_date ?? null;
  const lastDailyForecast = tftAnalysis?.prediction?.daily_forecasts?.[
    (tftAnalysis?.prediction?.daily_forecasts?.length ?? 0) - 1
  ];
  const tftQ10Price =
    tftReferencePrice != null && tftWeeklyQ10 != null
      ? tftReferencePrice * (1 + tftWeeklyQ10)
      : (lastDailyForecast?.price_q10 ?? null);
  const tftQ90Price =
    tftReferencePrice != null && tftWeeklyQ90 != null
      ? tftReferencePrice * (1 + tftWeeklyQ90)
      : (lastDailyForecast?.price_q90 ?? null);
  const tftAnomaly = tftAnalysis?.prediction?.anomaly_detected;
  const tftStalenessDays = tftAnalysis?.prediction?.baseline_staleness_days ?? 0;
  const tftBaselineIsStale = tftStalenessDays >= 3;
  const tftWeeklyDa = tftMetrics?.weekly_directional_accuracy;
  const coneSkewRatio =
    tftAnalysis?.cone_skew_ratio ??
    tftAnalysis?.weekly_forecast?.cone_skew_ratio ??
    (tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ10 < -1e-4 && tftWeeklyQ90 > 1e-4
      ? tftWeeklyQ90 / -tftWeeklyQ10
      : null);
  const coneSkewBadge =
    coneSkewRatio != null && Number.isFinite(coneSkewRatio)
      ? coneSkewRatio >= 1.15
        ? t('overview.skewUpside', { ratio: fmt.num(coneSkewRatio, 2) })
        : coneSkewRatio <= 0.87
          ? t('overview.skewDownside', { ratio: fmt.num(1 / coneSkewRatio, 2) })
          : t('overview.skewBalanced')
      : null;
  const tftRiskLevel = tftAnalysis?.risk_level;
  const tftRiskPips = tftRiskLevel === 'HIGH' ? 3 : tftRiskLevel === 'MEDIUM' ? 2 : tftRiskLevel === 'LOW' ? 1 : 0;
  const volStress = tftAnalysis?.volatility_stress ?? tftAnalysis?.weekly_forecast?.volatility_stress ?? tftAnalysis?.prediction?.volatility_stress ?? null;
  const volStressLabel = volStress?.regime === 'HIGH_STRESS'
    ? t('header.stressHigh')
    : volStress?.regime === 'ELEVATED'
      ? t('header.stressElevated')
      : t('header.stressCalm');
  const volStressTooltip = volStress?.enabled
    ? `${volStressLabel}${volStress.risk_budget_mult != null ? ` · ${fmt.pct(volStress.risk_budget_mult, 0)} ${fmt.lower(t('ticket.riskBudget'))}` : ''}${volStress.har_vol5_pct != null ? ` · ±${fmt.pct(volStress.har_vol5_pct, 1, { isRatio: false })} ${t('ticket.swing5d')}` : ''}`
    : undefined;
  const volStressRibbonTone: 'good' | 'bad' | 'copper' | 'neutral' =
    volStress?.regime === 'HIGH_STRESS'
      ? 'bad'
      : volStress?.regime === 'ELEVATED'
        ? 'copper'
        : volStress?.enabled
          ? 'good'
          : 'neutral';

  const newsSentimentIndex = sentimentSummary.data?.index;
  const catalystRadar = sentimentSummary.data?.catalyst_radar ?? null;

  const deskPulse = useMemo<DeskPulseItem[]>(() => {
    const items: DeskPulseItem[] = [];
    if (tftSignalLabel && tftSignalLabel !== '—' && tftSignalLabel !== t('common.unavailable')) {
      items.push({
        id: 'posture',
        label: t('brief.pulsePosture'),
        value: tftSignalLabel,
        tone:
          tftSignalDir === 'BULLISH'
            ? 'good'
            : tftSignalDir === 'BEARISH'
              ? 'bad'
              : 'copper',
      });
    }
    if (volStress?.enabled) {
      const ratio = volStress.stress_ratio;
      const trend =
        typeof ratio === 'number' && Number.isFinite(ratio)
          ? ratio < 0.98
            ? ` · ${t('brief.volCooling')}`
            : ratio > 1.05
              ? ` · ${t('brief.volRising')}`
              : ''
          : '';
      items.push({
        id: 'volatility',
        label: t('brief.pulseVolatility'),
        value: `${volStressLabel}${trend}`,
        tone: volStressRibbonTone,
      });
    }
    const sent = sentimentSummary.data;
    if (sent && sent.source !== 'none') {
      const count = sent.data_freshness?.article_count_window ?? sent.components?.sample_size ?? 0;
      const sentLabel = localizeSentimentLabel(sent.label, readyLocale, t);
      items.push({
        id: 'news',
        label: t('brief.pulseNewsFlow'),
        value: count > 0 ? `${sentLabel} · ${t('brief.storiesShort', { count: fmt.int(count) })}` : sentLabel,
        tone:
          sent.label === 'Bullish'
            ? 'good'
            : sent.label === 'Bearish'
              ? 'bad'
              : 'neutral',
      });
    }
    const encoderSignals = explain?.variable_selection?.encoder ?? [];
    const leadSignal = encoderSignals.find((s) => {
      const feat = (s.feature ?? '').toLowerCase();
      const cat = (s.category ?? '').toLowerCase();
      return !feat.includes('day_of_week') && cat !== 'calendar';
    });
    if (leadSignal && typeof leadSignal.weight === 'number' && Number.isFinite(leadSignal.weight)) {
      const leadName = localizeFeatureLabel(leadSignal.feature, leadSignal.label, readyLocale);
      items.push({
        id: 'lead',
        label: t('brief.pulseLeadSignal'),
        value: `${leadName} · ${fmt.pct(leadSignal.weight, 0)}`,
        tone: 'neutral',
      });
    }
    return items;
  }, [
    explain?.variable_selection?.encoder,
    fmt,
    readyLocale,
    sentimentSummary.data,
    t,
    tftSignalDir,
    tftSignalLabel,
    volStress,
    volStressLabel,
    volStressRibbonTone,
  ]);

  const qMedianMarkerPct =
    tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ90 > tftWeeklyQ10 && tftReturn != null
      ? Math.max(4, Math.min(96, ((tftReturn - tftWeeklyQ10) / (tftWeeklyQ90 - tftWeeklyQ10)) * 100))
      : 50;
  const qZeroMarkerPct =
    tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ10 < 0 && tftWeeklyQ90 > 0
      ? Math.max(3, Math.min(97, ((0 - tftWeeklyQ10) / (tftWeeklyQ90 - tftWeeklyQ10)) * 100))
      : null;

  const cuprumTelemetry = useMemo(
    () => ({
      activeSymbol: COPPER_INSTRUMENT.canonicalSymbol,
      trendPct: quoteChange?.percent ?? (tftReturn != null ? tftReturn * 100 : null),
      conviction: tftRiskLevel ?? null,
      confidenceScore: tftWeeklyDa ?? null,
      sentimentScore: newsSentimentIndex ?? null,
      regime: tftDegraded ? 'degraded' : tftSignalDir ?? tftDirection ?? null,
      isStale: tftBaselineIsStale,
      hasError: Object.keys(loadErrors).length > 0,
      quote: {
        symbol: COPPER_INSTRUMENT.canonicalSymbol,
        price: quotePrice,
        previous_close: latestHistoryPrice,
        change: quoteChange?.delta ?? null,
        change_pct: quoteChange?.percent ?? null,
        currency: 'USD / lb',
        as_of: tftReferenceDate ?? null,
        fetched_at: lastLiveUpdateAt?.toISOString() ?? null,
        market_status: livePrice != null ? 'LIVE' : 'SETTLED',
      },
      forecast: tftAnalysis,
      sentiment: sentimentSummary.data ?? null,
      commentary,
      explain,
      tftAnalysis,
      loading: commentaryLoading || isInitialLoad,
      error: loadErrors.commentary || loadErrors.explain || null,
    }),
    [
      commentary,
      commentaryLoading,
      explain,
      isInitialLoad,
      lastLiveUpdateAt,
      latestHistoryPrice,
      livePrice,
      loadErrors,
      newsSentimentIndex,
      quoteChange?.delta,
      quoteChange?.percent,
      quotePrice,
      sentimentSummary.data,
      tftAnalysis,
      tftBaselineIsStale,
      tftDegraded,
      tftDirection,
      tftReferenceDate,
      tftReturn,
      tftRiskLevel,
      tftSignalDir,
      tftWeeklyDa,
    ],
  );
  useCuprumFeed(cuprumTelemetry);

  if (isInitialLoad && !history && !tftAnalysis) {
    return <OverviewSkeleton />;
  }

  const focusFallback = (
    <div className="cm-tab-fallback" role="status">
      {t('overview.loadingFocus')}
    </div>
  );
  const longTermFallback = (
    <div className="cm-tab-fallback" role="status">
      {t('overview.loadingLongTerm')}
    </div>
  );
  const newsFallback = (
    <div className="cm-tab-fallback" role="status">
      <span className="cm-inline-loader" aria-hidden="true" />
      <span>{t('overview.loadingNews')}</span>
    </div>
  );

  const errorLabelMap: Record<string, string> = {
    history: t('overview.err.history'),
    forecast: t('overview.err.forecast'),
    explain: t('overview.err.explain'),
    commentary: t('overview.err.commentary'),
  };

  return (
    <div className="cm-market-dashboard cm-desk-v2" data-cm-dashboard-ready={isInitialLoad ? 'false' : 'true'}>
      {/* Compact 2-Row Entity Header + Metals Ticker + Market Stress + 4 Analytical Tabs */}
      <DeskCommandBar
        symbol={COPPER_INSTRUMENT.canonicalSymbol}
        quotePrice={quotePrice}
        latestHistoryPrice={latestHistoryPrice}
        livePrice={livePrice}
        quoteChange={quoteChange}
        stressValue={volStress?.enabled ? volStressLabel : (tftRiskLevel ? t(`risk.${tftRiskLevel}` as 'risk.LOW' | 'risk.MEDIUM' | 'risk.HIGH') : '—')}
        stressBadge={volStress?.risk_budget_mult != null ? fmt.pct(volStress.risk_budget_mult, 0) : 'RISK'}
        stressTooltip={volStressTooltip}
        stressTone={volStressRibbonTone}
        referenceDate={tftReferenceDate}
        activeTab={activeTab}
        onTabChange={handleTabChange}
        onOpenPalette={handleOpenPalette}
        isRefreshing={isRefreshing}
        onRefresh={handleManualRefresh}
      />

      {Object.keys(loadErrors).length > 0 && (
        <div className="cm-dashboard-alerts" role="status" aria-live="polite" data-cm-route-reveal="surface">
          <AlertTriangle size={14} aria-hidden="true" />
          <strong>{t('overview.alertTitle')}</strong>
          <span>{Object.keys(loadErrors).map((k) => errorLabelMap[k] ?? k).join(' · ')}</span>
        </div>
      )}

      {/* Active Tab Panel */}
      <div className="cm-desk-tabpanel" role="tabpanel" aria-label={activeTab === 'desk' ? t('tab.desk') : activeTab === 'macro' ? t('tab.macro') : activeTab === 'news' ? t('tab.news') : t('tab.map')}>
        {activeTab === 'desk' && (
          <div className="cm-desk-grid" data-cm-route-reveal="surface">
            {/* Left ~66%: Completely Borderless Canvas */}
            <div className="cm-desk-canvas">
              <div id="price-forecast" className="cm-desk-chart-canvas">
                <PriceForecastChart
                  history={history?.data ?? []}
                  forecast={tftAnalysis}
                  historyError={!!loadErrors.history}
                  forecastError={!!loadErrors.forecast}
                  tactical5d={tactical5d}
                  referenceDate={tftReferenceDate}
                />
              </div>

              <hr className="cm-hairline-rule" />

              <ResearchBriefPanel
                commentary={commentary}
                commentaryLoading={commentaryLoading}
                commentaryError={loadErrors.commentary}
                catalystRadar={catalystRadar}
                deskPulse={deskPulse}
              />
            </div>

            {/* Right ~34%: Single Elevated Bordered Decision Ticket */}
            <Tactical5DTicket
              tftAnalysis={tftAnalysis}
              tftDegraded={tftDegraded}
              tftDegradedMessage={tftDegradedMessage}
              tftSignalDir={tftSignalDir}
              tftSignalLabel={tftSignalLabel}
              tftBiasHeadline={tftBiasHeadline}
              tftReturn={tftReturn}
              tftWeeklyQ10={tftWeeklyQ10}
              tftWeeklyQ90={tftWeeklyQ90}
              tftQ10Price={tftQ10Price}
              tftQ90Price={tftQ90Price}
              tftReferencePrice={tftReferencePrice}
              tftBaselineIsStale={tftBaselineIsStale}
              tftStalenessDays={tftStalenessDays}
              tftAnomaly={tftAnomaly}
              coneSkewRatio={coneSkewRatio}
              coneSkewBadge={coneSkewBadge}
              tftRiskPips={tftRiskPips}
              qMedianMarkerPct={qMedianMarkerPct}
              qZeroMarkerPct={qZeroMarkerPct}
              volStress={volStress}
              volStressLabel={volStressLabel}
              tactical5d={tactical5d}
              catalystRadar={catalystRadar}
              loadError={loadErrors.forecast}
              mergedTftMetrics={mergedTftMetrics}
              tftQualityGate={tftQualityGate}
              reliabilityUnavailable={!!loadErrors.forecast && !tftSummary.data}
            />
          </div>
        )}

        {activeTab === 'macro' && (
          <div className="cm-macro-tab" data-cm-route-reveal="surface">
            <section id="long-term-outlook" aria-label={t('overview.ltSectionAria')}>
              <Suspense fallback={longTermFallback}>
                <LongTermOutlookPanel
                  symbol={DEFAULT_COPPER_SYMBOL}
                  commentary={commentary}
                />
              </Suspense>
            </section>

            <hr className="cm-hairline-rule" />

            <section id="neural-analysis" className="cm-focus-section" aria-label={t('overview.signalsSectionAria')}>
              <div className="cm-focus-section__head">
                <div>
                  <span className="cm-radar-card__eyebrow">{t('overview.signalsEyebrow')}</span>
                  <h2 className="cm-focus-section__title cm-display-serif">{t('overview.signalsTitle')}</h2>
                </div>
                <span className="cm-focus-disclaimer">
                  {t('overview.signalsDisclaimer')}
                </span>
              </div>
              <div id="tft-focus">
                <Suspense fallback={focusFallback}>
                  <ModelFocusPanel
                    data={explain}
                    error={loadErrors.explain}
                    tftAnalysis={tftAnalysis}
                  />
                </Suspense>
              </div>
            </section>
          </div>
        )}

        {activeTab === 'news' && (
          <div id="news-intelligence" className="cm-news-tab" data-cm-route-reveal="surface">
            <Suspense fallback={newsFallback}>
              <NewsIntelligencePanel
                sentimentSummary={sentimentSummary.data ?? null}
                copperQuote={
                  quoteChange?.percent != null
                    ? { price: quotePrice, changePercent: quoteChange.percent }
                    : null
                }
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'map' && (
          <section
            id="market-map"
            className="cm-map-tab"
            aria-label={t('overview.mapSectionAria')}
            data-cm-route-reveal="surface"
          >
            <Suspense fallback={<MapSkeleton />}>
              <HeatmapPanel />
            </Suspense>
          </section>
        )}
      </div>
    </div>
  );
};
