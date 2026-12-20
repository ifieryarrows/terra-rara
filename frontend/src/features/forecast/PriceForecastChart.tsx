import { memo, useCallback, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { HistoryDataPoint, Tactical5DScenarioBlock, TFTAnalysisResponse } from '../../types';
import { chartTokens as theme } from '../../design/chart-tokens';
import { DataTable } from '../../components/ui/DataTable';
import { ViewState } from '../../components/ui/ViewState';
import { finite, formatAxisPrice, formatChartDate, formatPrice, formatReturnPct, preparePriceChart, type PriceChartRow } from './chart-data';

import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeStance } from '../../i18n/domain';
import { DESK_COMMAND_EVENT } from '../dashboard/deskCommands';

const HISTORY_WINDOWS = [30, 90, 180] as const;
type PreparedPriceChart = ReturnType<typeof preparePriceChart>;

interface DotRenderProps {
  cx?: number;
  cy?: number;
  index?: number;
  payload?: PriceChartRow;
}

interface ChartHoverStore {
  getSnapshot: () => PriceChartRow | null;
  set: (row: PriceChartRow | null) => void;
  queue: (row: PriceChartRow | null) => void;
  cancel: () => void;
  subscribe: (listener: () => void) => () => void;
}

function createHoverStore(): ChartHoverStore {
  let current: PriceChartRow | null = null;
  let pending: PriceChartRow | null = null;
  let raf = 0;
  const listeners = new Set<() => void>();
  const set = (next: PriceChartRow | null) => {
    if (current === next || (current && next && current.date === next.date && current.isForecast === next.isForecast)) return;
    current = next;
    listeners.forEach(fn => fn());
  };
  const cancel = () => {
    if (raf) {
      window.cancelAnimationFrame(raf);
      raf = 0;
    }
    pending = null;
  };
  return {
    getSnapshot: () => current,
    set,
    queue: (row) => {
      pending = row;
      if (raf) return;
      raf = window.requestAnimationFrame(() => {
        raf = 0;
        set(pending);
      });
    },
    cancel,
    subscribe: (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

function impulseToneClass(impulse: string | null | undefined): string {
  const normalized = impulse?.toUpperCase();
  if (normalized === 'BULLISH') return 'cm-tone-good';
  if (normalized === 'BEARISH') return 'cm-tone-bad';
  return 'cm-tone-neutral';
}

function returnToneClass(value: number | null | undefined): string {
  if (!finite(value) || Math.abs(value * 100) < 0.005) return 'cm-tone-neutral';
  return value > 0 ? 'cm-tone-good' : 'cm-tone-bad';
}

export function PriceTooltip({ active, payload, corridorMode, onActiveRowChange }: {
  active?: boolean;
  payload?: Array<{ payload: PriceChartRow }>;
  corridorMode?: 'bull_target' | 'bear_target' | 'hold_zone';
  onActiveRowChange?: (row: PriceChartRow | null) => void;
}) {
  const { readyLocale, t } = usePreferences();
  const row = payload?.[0]?.payload ?? null;
  useEffect(() => {
    if (!onActiveRowChange) return;
    onActiveRowChange(active && row ? row : null);
  }, [active, row, onActiveRowChange]);

  if (!active || !row) return null;
  const hasConviction = Array.isArray(row.priceConvictionRange) && row.priceConvictionRange.length === 2;
  const hasReturnRange = finite(row.returnQ10) && finite(row.returnQ90);
  const corridorLabel = corridorMode === 'bull_target'
    ? t('chart.bullZone')
    : corridorMode === 'bear_target'
      ? t('chart.bearZone')
      : t('chart.holdZone');
  const horizonTag = row.isForecast
    ? (finite(row.day) ? t('focus.dayForecast', { day: row.day }) : t('focus.forecastUsd'))
    : 'USD / lb';

  return (
    <div className="cm-chart-tooltip w-[min(18.5rem,80vw)] rounded-lg border border-[var(--cm-border)] bg-[var(--cm-surface)]/95 px-3.5 py-2.5 text-xs text-[var(--cm-text)] shadow-lg backdrop-blur-md">
      <div className="mb-1.5 grid grid-cols-[6.25rem_minmax(0,1fr)] items-center gap-3 border-b border-[var(--cm-border)] pb-1.5 tabular-nums">
        <p className="font-medium text-[var(--cm-text)]">{formatChartDate(row.date, false, readyLocale)}</p>
        <strong className={row.isForecast ? 'text-right font-semibold tracking-wider text-[var(--cm-forecast)] uppercase' : 'text-right font-semibold tracking-wider text-[var(--cm-copper)] uppercase'}>
          {horizonTag}
        </strong>
      </div>
      <div className="space-y-1 tabular-nums">
        {finite(row.price) && <p className="text-[var(--cm-text)]">{t('chart.close')}: {formatPrice(row.price, readyLocale)}</p>}
        {row.isForecast && (
          <>
            <div className="flex items-baseline justify-between gap-4">
              <p className="font-medium text-[var(--cm-text)]">{t('chart.median')}: {formatPrice(row.priceMedian, readyLocale)}</p>
              {finite(row.cumulativeReturn) && (
                <span className={returnToneClass(row.cumulativeReturn)}>{formatReturnPct(row.cumulativeReturn, true, readyLocale)}</span>
              )}
            </div>
            {Array.isArray(row.directionalCorridorRange) && row.directionalCorridorRange.length === 2 && (
              <p className="text-[var(--cm-text)] font-medium">
                {corridorLabel}: {formatPrice(row.directionalCorridorRange[0], readyLocale)} – {formatPrice(row.directionalCorridorRange[1], readyLocale)}
              </p>
            )}
            {hasConviction && corridorMode !== 'hold_zone' && (
              <p className="text-[var(--cm-muted)]">
                {t('chart.core50')}: {formatPrice(row.priceConvictionRange![0], readyLocale)} – {formatPrice(row.priceConvictionRange![1], readyLocale)}
              </p>
            )}
            <div className="flex items-baseline justify-between gap-3 text-[var(--cm-muted)]">
              <p>Q10: {formatPrice(row.priceQ10, readyLocale)}</p>
              <p>Q90: {formatPrice(row.priceQ90, readyLocale)}</p>
            </div>
            {hasReturnRange && (
              <p className="border-t border-[var(--cm-border)] pt-1 text-[11px] text-[var(--cm-muted)]">
                {t('chart.range80Lower')}: {formatReturnPct(row.returnQ10, true, readyLocale)} {t('common.to')} {formatReturnPct(row.returnQ90, true, readyLocale)}
              </p>
            )}
          </>
        )}
      </div>
    </div>
  );
}

/** Isolated readout subscriber so pointer/keyboard hover updates only this strip. */
const ChartHoverReadout = memo(function ChartHoverReadout({
  store,
  chart,
  invalidationStopPrice,
}: {
  store: ChartHoverStore;
  chart: PreparedPriceChart;
  invalidationStopPrice?: number | null;
}) {
  const { readyLocale, t } = usePreferences();
  const activeRow = useSyncExternalStore(store.subscribe, store.getSnapshot, () => null);
  const forecastRow = activeRow
    ? (activeRow.isForecast ? activeRow : null)
    : (chart.hasForecast ? chart.horizonRow : null);
  const medianRet = activeRow?.isForecast
    ? activeRow.cumulativeReturn
    : (chart.weeklyReturn ?? chart.horizonRow?.cumulativeReturn ?? null);
  const q10Ret = activeRow?.isForecast
    ? activeRow.returnQ10
    : (chart.weeklyQ10Return ?? chart.horizonRow?.returnQ10 ?? null);
  const q90Ret = activeRow?.isForecast
    ? activeRow.returnQ90
    : (chart.weeklyQ90Return ?? chart.horizonRow?.returnQ90 ?? null);
  const horizonTitle = activeRow
    ? (finite(activeRow.day) ? t('focus.dayNum', { day: activeRow.day }) : t('chart.forecast'))
    : t('chart.horizon5d');

  const slotDate = activeRow
    ? formatChartDate(activeRow.date, false, readyLocale)
    : forecastRow
      ? formatChartDate(forecastRow.date, true, readyLocale)
      : (chart.lastDate ? formatChartDate(chart.lastDate, true, readyLocale) : '—');

  const isHoveringForecast = Boolean(activeRow?.isForecast && forecastRow);
  const toRet = (px: number) => (finite(chart.refPrice) && chart.refPrice > 0 ? px / chart.refPrice - 1 : null);
  const isBull = chart.corridorMode === 'bull_target';
  const isBear = chart.corridorMode === 'bear_target';
  const isDirectional = isBull || isBear;

  let zoneLabel = `${t('chart.range80')} `;
  let zonePriceText = forecastRow ? `${formatPrice(forecastRow.priceQ10, readyLocale)} – ${formatPrice(forecastRow.priceQ90, readyLocale)}` : '—';
  let zoneRetLow: number | null = finite(q10Ret) ? q10Ret : null;
  let zoneRetHigh: number | null = finite(q90Ret) ? q90Ret : null;
  let zoneRetTone: string = 'text-[var(--cm-muted)]';

  if (forecastRow) {
    if (isDirectional) {
      zoneLabel = `${isBull ? t('chart.bullZone') : t('chart.bearZone')} `;
      zoneRetTone = returnToneClass(isBull ? 1 : -1);
      const hoveredRange = isHoveringForecast && Array.isArray(forecastRow.directionalCorridorRange) && forecastRow.directionalCorridorRange.length === 2
        ? forecastRow.directionalCorridorRange
        : null;
      if (hoveredRange && finite(hoveredRange[0]) && finite(hoveredRange[1])) {
        zonePriceText = `${formatPrice(hoveredRange[0], readyLocale)} – ${formatPrice(hoveredRange[1], readyLocale)}`;
        zoneRetLow = toRet(hoveredRange[0]);
        zoneRetHigh = toRet(hoveredRange[1]);
      } else if (chart.corridorSummary && finite(chart.corridorSummary.zone_low_price) && finite(chart.corridorSummary.zone_high_price)) {
        zonePriceText = `${formatPrice(chart.corridorSummary.zone_low_price, readyLocale)} – ${formatPrice(chart.corridorSummary.zone_high_price, readyLocale)}`;
        zoneRetLow = finite(chart.corridorSummary.zone_low_return) ? chart.corridorSummary.zone_low_return : toRet(chart.corridorSummary.zone_low_price);
        zoneRetHigh = finite(chart.corridorSummary.zone_high_return) ? chart.corridorSummary.zone_high_return : toRet(chart.corridorSummary.zone_high_price);
      } else if (Array.isArray(forecastRow.directionalCorridorRange) && finite(forecastRow.directionalCorridorRange[0]) && finite(forecastRow.directionalCorridorRange[1])) {
        zonePriceText = `${formatPrice(forecastRow.directionalCorridorRange[0], readyLocale)} – ${formatPrice(forecastRow.directionalCorridorRange[1], readyLocale)}`;
        zoneRetLow = toRet(forecastRow.directionalCorridorRange[0]);
        zoneRetHigh = toRet(forecastRow.directionalCorridorRange[1]);
      }
    } else {
      const hoveredHold = isHoveringForecast && Array.isArray(forecastRow.directionalCorridorRange) && forecastRow.directionalCorridorRange.length === 2
        ? forecastRow.directionalCorridorRange
        : (isHoveringForecast && finite(forecastRow.priceQ25) && finite(forecastRow.priceQ75)
          ? [forecastRow.priceQ25, forecastRow.priceQ75] as [number, number]
          : null);
      if (hoveredHold && finite(hoveredHold[0]) && finite(hoveredHold[1])) {
        zoneLabel = `${t('chart.holdZone')} `;
        zonePriceText = `${formatPrice(hoveredHold[0], readyLocale)} – ${formatPrice(hoveredHold[1], readyLocale)}`;
        zoneRetLow = toRet(hoveredHold[0]);
        zoneRetHigh = toRet(hoveredHold[1]);
      } else if (chart.corridorSummary && finite(chart.corridorSummary.hold_low_price) && finite(chart.corridorSummary.hold_high_price)) {
        zoneLabel = `${t('chart.holdZone')} `;
        zonePriceText = `${formatPrice(chart.corridorSummary.hold_low_price, readyLocale)} – ${formatPrice(chart.corridorSummary.hold_high_price, readyLocale)}`;
        zoneRetLow = finite(chart.corridorSummary.hold_low_return) ? chart.corridorSummary.hold_low_return : toRet(chart.corridorSummary.hold_low_price);
        zoneRetHigh = finite(chart.corridorSummary.hold_high_return) ? chart.corridorSummary.hold_high_return : toRet(chart.corridorSummary.hold_high_price);
      } else if (finite(forecastRow.priceQ25) && finite(forecastRow.priceQ75)) {
        zoneLabel = `${t('chart.holdZone')} `;
        zonePriceText = `${formatPrice(forecastRow.priceQ25, readyLocale)} – ${formatPrice(forecastRow.priceQ75, readyLocale)}`;
        zoneRetLow = toRet(forecastRow.priceQ25);
        zoneRetHigh = toRet(forecastRow.priceQ75);
      }
    }
  }

  return (
    <div className="cm-chart-readout tabular-nums">
      <div className="cm-chart-readout__left">
        <span className="cm-chart-readout__date">{slotDate}</span>
        {forecastRow ? (
          <>
            <span className="cm-chart-readout__tag cm-chart-readout__tag--forecast">{horizonTitle}</span>
            {activeRow?.isForecast && (
              <span className="text-[var(--cm-text)]">
                {t('chart.median')} <strong className="font-semibold text-[var(--cm-text)]">{formatPrice(forecastRow.priceMedian, readyLocale)}</strong>{' '}
                <span className={returnToneClass(medianRet)}>{formatReturnPct(medianRet, true, readyLocale)}</span>
              </span>
            )}
            <span className="text-[var(--cm-muted)]">
              {zoneLabel}
              <span className="text-[var(--cm-text)]">{zonePriceText}</span>
              {finite(zoneRetLow) && finite(zoneRetHigh) && (
                <span className={isDirectional ? zoneRetTone : 'ml-1.5 text-[var(--cm-muted)]'}>
                  {' '}({formatReturnPct(zoneRetLow, true, readyLocale)} {t('common.to')} {formatReturnPct(zoneRetHigh, true, readyLocale)})
                </span>
              )}
              {isDirectional && finite(invalidationStopPrice) && (
                <>
                  {' · '}
                  <span className="cm-tone-bad">{t('chart.stop')} {formatPrice(invalidationStopPrice, readyLocale)}</span>
                </>
              )}
            </span>
          </>
        ) : activeRow ? (
          <span className="text-[var(--cm-text)]">
            {t('chart.close')} <strong className="font-semibold text-[var(--cm-text)]">{formatPrice(activeRow.price, readyLocale)}</strong>
          </span>
        ) : (
          <>
            <span className="cm-chart-readout__tag cm-chart-readout__tag--copper">{t('chart.lastClose')}</span>
            <span className="font-semibold text-[var(--cm-text)]">{formatPrice(chart.lastPrice, readyLocale)}</span>
            <span className="text-[var(--cm-muted)]">
              {chart.degraded ? t('chart.noForecast') : t('chart.histOnly')}
            </span>
          </>
        )}
      </div>

      {/* Next-day diagnostic kept distinct from the 5D horizon */}
      {chart.hasForecast && (chart.t1Impulse || finite(chart.t1Return)) && (
        <div className="cm-chart-readout__t1">
          <span className="text-[var(--cm-muted)] uppercase tracking-wider">{t('chart.nextDay')}</span>
          <span className={`font-semibold tracking-wide ${impulseToneClass(chart.t1Impulse)}`}>
            {localizeStance(chart.t1Impulse ?? 'NEUTRAL', readyLocale, t)}
            {finite(chart.t1Return) ? ` ${formatReturnPct(chart.t1Return, true, readyLocale)}` : ''}
          </span>
        </div>
      )}
    </div>
  );
});

const ChartDataDisclosure = memo(function ChartDataDisclosure({
  rows,
  detailsRef,
}: {
  rows: PriceChartRow[];
  detailsRef: React.RefObject<HTMLDetailsElement>;
}) {
  const { readyLocale, t } = usePreferences();
  const [tableOpen, setTableOpen] = useState(false);
  return (
    <details
      ref={detailsRef}
      className="cm-chart-table"
      onToggle={event => setTableOpen(event.currentTarget.open)}
    >
      <summary>{t('chart.viewData')}</summary>
      {tableOpen && (
        <DataTable caption={t('chart.tableCaption')}>
          <thead>
            <tr>
              {[t('chart.colDate'), t('chart.colObserved'), t('chart.colMedian'), 'Q10', 'Q90', t('chart.colCumRet')].map(label => (
                <th key={label} scope="col">{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={`${row.date}-${index}`}>
                <th scope="row">{row.date.slice(0, 10)}</th>
                {[
                  formatPrice(row.price, readyLocale),
                  formatPrice(row.isForecast ? row.priceMedian : null, readyLocale),
                  formatPrice(row.isForecast ? row.priceQ10 : null, readyLocale),
                  formatPrice(row.isForecast ? row.priceQ90 : null, readyLocale),
                  formatReturnPct(row.isForecast ? row.cumulativeReturn : null, true, readyLocale),
                ].map((value, column) => (
                  <td key={column}>{value}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </DataTable>
      )}
    </details>
  );
});

export const PriceForecastChart = memo(function PriceForecastChart({
  history,
  forecast,
  historyError,
  tactical5d,
  referenceDate,
}: {
  history: HistoryDataPoint[];
  forecast: TFTAnalysisResponse | null;
  historyError?: boolean;
  forecastError?: boolean;
  tactical5d?: Tactical5DScenarioBlock | null;
  referenceDate?: string | null;
}) {
  const { readyLocale, t, fmt } = usePreferences();
  const id = useId();
  const uid = id.replace(/:/g, '');
  const detailsRef = useRef<HTMLDetailsElement>(null);
  const reducedMotion = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const [count, setCount] = useState(30);
  const [medianVisible, setMedianVisible] = useState(true);
  const [riskConeVisible, setRiskConeVisible] = useState(false);
  const [stopVisible, setStopVisible] = useState(true);
  const chart = useMemo(() => preparePriceChart(history, forecast, count, tactical5d), [history, forecast, count, tactical5d]);
  const [animateSeries, setAnimateSeries] = useState(true);
  const hoverStore = useMemo(createHoverStore, []);

  // Listen to global command palette events for chart window & data table
  useEffect(() => {
    const onCommand = (event: Event) => {
      const detail = (event as CustomEvent<{ type?: string; value?: number }>).detail;
      if (!detail) return;
      if (detail.type === 'window' && (detail.value === 30 || detail.value === 90 || detail.value === 180)) {
        setAnimateSeries(false);
        setCount(detail.value);
      } else if (detail.type === 'chart-data' && detailsRef.current) {
        detailsRef.current.open = true;
        detailsRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    };
    window.addEventListener(DESK_COMMAND_EVENT, onCommand);
    return () => window.removeEventListener(DESK_COMMAND_EVENT, onCommand);
  }, []);

  const isDirectionalActive = chart.hasForecast && (chart.corridorMode === 'bull_target' || chart.corridorMode === 'bear_target');
  const invalidationStopPrice = isDirectionalActive
    ? (tactical5d?.enabled && tactical5d.signal_active && finite(tactical5d.invalidation_price)
      ? tactical5d.invalidation_price
      : (finite(chart.corridorSummary?.invalidation_price) ? chart.corridorSummary.invalidation_price : null))
    : null;

  const yDomain = useMemo<[number, number]>(() => {
    const baseDomain = riskConeVisible ? chart.domain : chart.focusedDomain;
    let [min, max] = baseDomain;
    if (stopVisible && invalidationStopPrice != null && finite(chart.lastPrice)) {
      if (Math.abs(invalidationStopPrice - chart.lastPrice) / chart.lastPrice <= 0.25) {
        min = Math.min(min, invalidationStopPrice);
        max = Math.max(max, invalidationStopPrice);
      }
      const pad = (max - min) * 0.06;
      if (pad > 0 && (min < baseDomain[0] || max > baseDomain[1])) {
        return [min - pad, max + pad];
      }
    }
    return [min, max];
  }, [chart.domain, chart.focusedDomain, chart.lastPrice, invalidationStopPrice, riskConeVisible, stopVisible]);

  const yDecimals = yDomain[1] - yDomain[0] < 0.08 ? 3 : 2;
  const horizonDate = chart.horizonRow?.date;
  const forecastCount = chart.rows.filter(r => r.isForecast).length;
  const animateActive = !reducedMotion && animateSeries;

  useEffect(() => {
    if (!animateSeries || chart.rows.length === 0) return;
    const delay = chart.hasForecast ? 1600 : 2500;
    const timer = window.setTimeout(() => setAnimateSeries(false), delay);
    return () => window.clearTimeout(timer);
  }, [animateSeries, chart.rows.length, chart.hasForecast]);

  useEffect(() => {
    hoverStore.set(null);
    return hoverStore.cancel;
  }, [chart, hoverStore]);

  const renderBridgeDot = useCallback((props: DotRenderProps) => {
    const { cx, cy, payload, index } = props;
    if (!chart.hasForecast || !payload || payload.date !== chart.lastDate || !finite(cx) || !finite(cy)) {
      return <g key={`b-${index ?? 0}`} />;
    }
    return (
      <g key={`bridge-${payload.date}`}>
        <circle cx={cx} cy={cy} r={6} fill="rgba(226, 154, 95, 0.22)" />
        <circle cx={cx} cy={cy} r={3.5} fill="#e29a5f" stroke="#06090f" strokeWidth={1.5} />
      </g>
    );
  }, [chart.hasForecast, chart.lastDate]);

  const renderHorizonDot = useCallback((props: DotRenderProps) => {
    const { cx, cy, payload, index } = props;
    if (!payload?.isForecast || payload.date !== horizonDate || !finite(cx) || !finite(cy)) {
      return <g key={`h-${index ?? 0}`} />;
    }
    return (
      <g key={`horizon-${payload.date}`}>
        <circle cx={cx} cy={cy} r={7.5} fill="rgba(110, 168, 254, 0.2)" />
        <circle cx={cx} cy={cy} r={4} fill="#6ea8fe" stroke="#06090f" strokeWidth={1.75} />
      </g>
    );
  }, [horizonDate]);

  const handleChartMouseMove = useCallback((state: unknown) => {
    const next = state as { activeTooltipIndex?: number; activePayload?: Array<{ payload?: PriceChartRow }> } | null;
    const nextRow = next?.activePayload?.[0]?.payload ?? (typeof next?.activeTooltipIndex === 'number' ? chart.rows[next.activeTooltipIndex] ?? null : null);
    hoverStore.queue(nextRow);
  }, [chart.rows, hoverStore]);

  const handleChartMouseLeave = useCallback(() => {
    hoverStore.cancel();
    hoverStore.set(null);
  }, [hoverStore]);

  if (!chart.rows.length) {
    return (
      <ViewState
        kind={historyError ? 'error' : 'empty'}
        title={historyError ? t('chart.errTitle') : t('chart.emptyTitle')}
        description={t('chart.emptyDesc')}
        compact
      />
    );
  }

  return (
    <div className="cm-price-chart cm-price-chart--legend">
      {/* Single unified 38px Robinhood Legend-style toolbar */}
      <div className="cm-chart-legend-bar">
        <div className="cm-chart-toolbar">
          <fieldset className="cm-chart-window">
            <legend className="sr-only">{t('chart.historyWindow')}</legend>
            <div className="cm-chart-window-options">
              {HISTORY_WINDOWS.map(size => (
                <button
                  key={size}
                  type="button"
                  aria-pressed={count === size}
                  aria-label={t('chart.lastClosesAria', { size })}
                  onClick={() => {
                    setAnimateSeries(false);
                    setCount(size);
                  }}
                >
                  {size}<span>{t('chart.daySuffix')}</span>
                </button>
              ))}
            </div>
          </fieldset>
        </div>

        <div className="cm-chart-legend" role="group" aria-label={t('chart.seriesAria')}>
          <button
            type="button"
            aria-pressed={medianVisible}
            disabled={!chart.hasForecast}
            onClick={() => setMedianVisible(value => !value)}
          >
            <i className="cm-chart-key cm-chart-key--median" aria-hidden="true" />
            {t('chart.forecastMedian')}
          </button>
          <button
            type="button"
            aria-pressed={riskConeVisible}
            disabled={!chart.hasForecast}
            title={t('chart.riskConeTitle')}
            onClick={() => setRiskConeVisible(value => !value)}
          >
            <i className="cm-chart-key cm-chart-key--range" aria-hidden="true" />
            {t('chart.riskCone')}
          </button>
          {invalidationStopPrice != null && (
            <button
              type="button"
              aria-pressed={stopVisible}
              title={t('chart.stopTitle')}
              onClick={() => setStopVisible(value => !value)}
            >
              <i className="cm-chart-key cm-chart-key--stop" aria-hidden="true" />
              {t('chart.stop')}
            </button>
          )}
          {referenceDate && (
            <span className="cm-chart-asof cm-tabular">{t('chart.asOf')} {referenceDate}</span>
          )}
        </div>
      </div>

      <div
        className="cm-price-plot flex flex-col"
        role="group"
        aria-label={t('chart.plotAria')}
        aria-describedby={`${id}-help`}
      >
        <ChartHoverReadout store={hoverStore} chart={chart} invalidationStopPrice={invalidationStopPrice} />

        <div className="min-h-0 w-full flex-1">
          <ResponsiveContainer width="100%" height="100%" debounce={60}>
            <ComposedChart
              accessibilityLayer
              data={chart.rows}
              margin={{ top: 14, right: 8, left: 0, bottom: 2 }}
              onMouseMove={handleChartMouseMove}
              onMouseLeave={handleChartMouseLeave}
            >
              <defs>
                <linearGradient id={`${uid}-copper-area`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#e29a5f" stopOpacity={0.22} />
                  <stop offset="65%" stopColor="#e29a5f" stopOpacity={0.04} />
                  <stop offset="100%" stopColor="#e29a5f" stopOpacity={0} />
                </linearGradient>
                <linearGradient id={`${uid}-fan-outer`} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#6ea8fe" stopOpacity={0.03} />
                  <stop offset="100%" stopColor="#6ea8fe" stopOpacity={0.08} />
                </linearGradient>
                <linearGradient id={`${uid}-fan-inner`} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#6ea8fe" stopOpacity={0.08} />
                  <stop offset="100%" stopColor="#6ea8fe" stopOpacity={0.16} />
                </linearGradient>
                <linearGradient id={`${uid}-corridor-bull`} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#34d399" stopOpacity={0.20} />
                  <stop offset="100%" stopColor="#34d399" stopOpacity={0.42} />
                </linearGradient>
                <linearGradient id={`${uid}-corridor-bear`} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#f47286" stopOpacity={0.20} />
                  <stop offset="100%" stopColor="#f47286" stopOpacity={0.42} />
                </linearGradient>
                <linearGradient id={`${uid}-corridor-hold`} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#e29a5f" stopOpacity={0.10} />
                  <stop offset="100%" stopColor="#e29a5f" stopOpacity={0.22} />
                </linearGradient>
              </defs>

              <CartesianGrid stroke="rgba(142, 155, 176, 0.08)" vertical={false} strokeDasharray="3 6" />
              <XAxis
                dataKey="date"
                tick={{ fill: theme.text, fontSize: 11 }}
                tickFormatter={value => formatChartDate(value, true, readyLocale)}
                axisLine={false}
                tickLine={false}
                minTickGap={32}
                interval="preserveStartEnd"
              />
              <YAxis
                orientation="right"
                domain={yDomain}
                tick={{ fill: theme.text, fontSize: 11 }}
                axisLine={false}
                tickLine={false}
                tickFormatter={value => formatAxisPrice(value, yDecimals, readyLocale)}
                width={62}
              />
              <Tooltip
                cursor={{ stroke: 'rgba(226, 154, 95, 0.4)', strokeWidth: 1, strokeDasharray: '3 3' }}
                content={<PriceTooltip corridorMode={chart.corridorMode} onActiveRowChange={hoverStore.set} />}
                isAnimationActive={false}
                wrapperStyle={{ zIndex: 20, pointerEvents: 'none' }}
              />

              {/* Historical close curve */}
              <Area
                isAnimationActive={animateActive}
                type="linear"
                dataKey="price"
                stroke={theme.copper}
                fill={`url(#${uid}-copper-area)`}
                strokeWidth={2}
                dot={renderBridgeDot}
                activeDot={{ r: 4.5, fill: '#e29a5f', stroke: '#06090f', strokeWidth: 2 }}
                connectNulls={false}
              />

              {/* Optional outer Q10–Q90 & symmetric Q25–Q75 risk envelopes (hidden by default) */}
              {riskConeVisible && (
                <>
                  <Area
                    isAnimationActive={false}
                    type="linear"
                    dataKey="priceRange"
                    stroke="none"
                    fill={`url(#${uid}-fan-outer)`}
                    connectNulls={false}
                    tooltipType="none"
                  />
                  {(['priceQ10', 'priceQ90'] as const).map(key => (
                    <Line
                      key={key}
                      isAnimationActive={false}
                      type="linear"
                      dataKey={key}
                      stroke={theme.forecast}
                      strokeWidth={1}
                      strokeDasharray="2 4"
                      strokeOpacity={0.55}
                      dot={false}
                      activeDot={false}
                      connectNulls={false}
                    />
                  ))}
                  <Area
                    isAnimationActive={false}
                    type="linear"
                    dataKey="priceConvictionRange"
                    stroke="none"
                    fill={`url(#${uid}-fan-inner)`}
                    connectNulls={false}
                    tooltipType="none"
                  />
                </>
              )}

              {/* Primary LT-style 5D Directional Quantile Corridor (always shown when forecast is active) */}
              {chart.hasForecast && (
                <Area
                  isAnimationActive={false}
                  type="linear"
                  dataKey="directionalCorridorRange"
                  stroke={
                    chart.corridorMode === 'bull_target'
                      ? '#34d399'
                      : chart.corridorMode === 'bear_target'
                        ? '#f47286'
                        : '#e29a5f'
                  }
                  strokeWidth={chart.corridorMode === 'hold_zone' ? 1.15 : 1.35}
                  strokeOpacity={chart.corridorMode === 'hold_zone' ? 0.55 : 0.9}
                  fill={`url(#${uid}-corridor-${chart.corridorMode === 'bull_target' ? 'bull' : chart.corridorMode === 'bear_target' ? 'bear' : 'hold'})`}
                  connectNulls={false}
                  tooltipType="none"
                />
              )}

              {/* Crisp Q50 median trajectory */}
              {medianVisible && (
                <Line
                  isAnimationActive={animateActive}
                  type="linear"
                  dataKey="priceMedian"
                  stroke="#6ea8fe"
                  strokeWidth={2.2}
                  strokeDasharray="5 3"
                  dot={renderHorizonDot}
                  activeDot={{ r: 5, fill: '#6ea8fe', stroke: '#06090f', strokeWidth: 2 }}
                  connectNulls={false}
                />
              )}

              {/* Opposite-side thin invalidation Stop line on active directional days */}
              {stopVisible && invalidationStopPrice != null && (
                <ReferenceLine
                  y={invalidationStopPrice}
                  stroke="rgba(244, 114, 134, 0.65)"
                  strokeWidth={1}
                  strokeDasharray="3 4"
                  label={{
                    value: `${t('chart.stop')} ${fmt.price(invalidationStopPrice, 2)}`,
                    position: chart.corridorMode === 'bear_target' ? 'insideTopLeft' : 'insideBottomLeft',
                    fill: '#f47286',
                    fontSize: 10,
                  }}
                />
              )}

              {chart.hasForecast && (
                <ReferenceLine
                  x={chart.lastDate}
                  stroke="rgba(226, 154, 95, 0.36)"
                  strokeDasharray="3 4"
                  label={{ value: t('chart.lastCloseChart'), position: 'insideBottomLeft', fill: '#e29a5f', fontSize: 10 }}
                />
              )}
              {chart.hasForecast && forecastCount >= 3 && horizonDate && (
                <ReferenceLine
                  x={horizonDate}
                  stroke="rgba(110, 168, 254, 0.28)"
                  strokeDasharray="2 4"
                  label={{ value: t('chart.horizonChart'), position: 'insideTopRight', fill: '#6ea8fe', fontSize: 10 }}
                />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="cm-chart-footer">
        <p id={`${id}-help`} className="cm-chart-note">
          {isDirectionalActive ? t('chart.noteDirectional') : t('chart.noteHold')}
        </p>
        <ChartDataDisclosure rows={chart.rows} detailsRef={detailsRef} />
      </div>
    </div>
  );
});
