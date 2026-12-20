import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import clsx from 'clsx';
import { fetchMarketPrices } from '../../api';
import { usePreferences } from '../../contexts/PreferencesContext';
import { useMarketHeatmap } from '../../hooks/useQueries';
import type { LocaleFormatters } from '../../i18n/format';
import type { TranslationKey } from '../../i18n/locales/en';

interface TickerQuote {
  symbol: string;
  labelKey?: TranslationKey;
  label: string;
  price: number;
  changePct: number | null;
}

const PRIORITY_SYMBOLS: ReadonlyArray<{ symbol: string; labelKey?: TranslationKey; label: string; decimals: number }> = [
  { symbol: 'GC=F', labelKey: 'ticker.gold', label: 'Gold', decimals: 0 },
  { symbol: 'SI=F', labelKey: 'ticker.silver', label: 'Silver', decimals: 2 },
  { symbol: 'PL=F', labelKey: 'ticker.plat', label: 'Plat', decimals: 0 },
  { symbol: 'PA=F', labelKey: 'ticker.pall', label: 'Pall', decimals: 0 },
  { symbol: 'ALI=F', labelKey: 'ticker.alum', label: 'Alum', decimals: 0 },
  { symbol: 'CL=F', labelKey: 'ticker.wti', label: 'WTI', decimals: 2 },
  { symbol: 'BZ=F', labelKey: 'ticker.brent', label: 'Brent', decimals: 2 },
  { symbol: 'NG=F', labelKey: 'ticker.natgas', label: 'NatGas', decimals: 2 },
  { symbol: 'DX-Y.NYB', labelKey: 'ticker.dxy', label: 'DXY', decimals: 2 },
  { symbol: 'FCX', label: 'FCX', decimals: 2 },
  { symbol: 'SCCO', label: 'SCCO', decimals: 2 },
  { symbol: 'COPX', label: 'COPX', decimals: 2 },
];

const PRIORITY_MAP = new Map(PRIORITY_SYMBOLS.map((entry, idx) => [entry.symbol, { ...entry, order: idx }]));
const TICKER_SPEED_PX_PER_SEC = 28;
const TICKER_EASE_MS = 220;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function collectHeatmapLeaves(node: unknown, out: Map<string, TickerQuote>) {
  if (!node || typeof node !== 'object') return;
  const obj = node as Record<string, unknown>;
  if (Array.isArray(obj.children)) {
    for (const child of obj.children) collectHeatmapLeaves(child, out);
    return;
  }
  const sym = typeof obj.name === 'string' ? obj.name : null;
  if (!sym) return;
  const meta = PRIORITY_MAP.get(sym);
  if (!meta) return;
  if (finite(obj.price)) {
    out.set(sym, {
      symbol: sym,
      labelKey: meta.labelKey,
      label: meta.label,
      price: obj.price,
      changePct: finite(obj.changePercent) ? obj.changePercent : null,
    });
  }
}

function formatTickerPrice(price: number, symbol: string, fmt: LocaleFormatters): string {
  const decimals = PRIORITY_MAP.get(symbol)?.decimals ?? 2;
  if (decimals === 0 || price >= 1000) {
    return fmt.int(Math.round(price));
  }
  return fmt.num(price, decimals);
}

export interface MetalsTickerStripProps {
  onSelectMap?: () => void;
}

export const MetalsTickerStrip = memo(function MetalsTickerStrip({ onSelectMap }: MetalsTickerStripProps) {
  const { t, fmt } = usePreferences();
  const heatmapQuery = useMarketHeatmap('market');
  const [fallbackPrices, setFallbackPrices] = useState<TickerQuote[]>([]);

  const heatmapQuotes = useMemo<TickerQuote[]>(() => {
    const found = new Map<string, TickerQuote>();
    collectHeatmapLeaves(heatmapQuery?.data, found);
    return Array.from(found.values()).sort(
      (a, b) => (PRIORITY_MAP.get(a.symbol)?.order ?? 99) - (PRIORITY_MAP.get(b.symbol)?.order ?? 99),
    );
  }, [heatmapQuery?.data]);

  // Fallback to lightweight cached /api/market-prices only when heatmap cache has no matching rows yet.
  useEffect(() => {
    if (heatmapQuotes.length >= 3 || typeof window === 'undefined') return;
    let active = true;
    fetchMarketPrices()
      .then((res) => {
        if (!active || !res?.symbols) return;
        const rows: TickerQuote[] = [];
        for (const spec of PRIORITY_SYMBOLS) {
          const entry = res.symbols[spec.symbol];
          if (entry && finite(entry.price)) {
            rows.push({
              symbol: spec.symbol,
              labelKey: spec.labelKey,
              label: spec.label,
              price: entry.price,
              changePct: finite(entry.change) ? entry.change : null,
            });
          }
        }
        if (rows.length > 0) setFallbackPrices(rows);
      })
      .catch(() => {
        // Best-effort ticker enrichment; fail open silently.
      });
    return () => {
      active = false;
    };
  }, [heatmapQuotes.length]);

  const quotes = heatmapQuotes.length > 0 ? heatmapQuotes : fallbackPrices;

  const railRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const setRef = useRef<HTMLDivElement>(null);
  const animRef = useRef<Animation | null>(null);
  const rampRafRef = useRef<number | null>(null);
  const hoveredRef = useRef(false);

  const stopAnim = useCallback(() => {
    if (rampRafRef.current !== null && typeof window !== 'undefined') {
      window.cancelAnimationFrame(rampRafRef.current);
      rampRafRef.current = null;
    }
    if (animRef.current) {
      animRef.current.cancel();
      animRef.current = null;
    }
  }, []);

  const rampPlayback = useCallback((targetRate: number) => {
    const anim = animRef.current;
    if (!anim || typeof window === 'undefined') return;
    if (rampRafRef.current !== null) {
      window.cancelAnimationFrame(rampRafRef.current);
      rampRafRef.current = null;
    }
    const startRate = typeof anim.playbackRate === 'number' ? anim.playbackRate : 1;
    const startTs = performance.now();
    const step = () => {
      const p = Math.min(1, Math.max(0, (performance.now() - startTs) / TICKER_EASE_MS));
      const eased = targetRate === 0 ? 1 - p : p * p;
      const rate = targetRate === 0 ? startRate * eased : startRate + (targetRate - startRate) * eased;
      anim.playbackRate = rate;
      if (p < 1) {
        rampRafRef.current = window.requestAnimationFrame(step);
      } else {
        anim.playbackRate = targetRate;
        rampRafRef.current = null;
      }
    };
    rampRafRef.current = window.requestAnimationFrame(step);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || quotes.length === 0) return;
    const reduced = typeof window.matchMedia === 'function'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const rail = railRef.current;
    const track = trackRef.current;
    const setEl = setRef.current;
    if (reduced || !rail || !track || !setEl || typeof track.animate !== 'function') {
      stopAnim();
      return;
    }

    const start = () => {
      stopAnim();
      const cycleWidth = setEl.getBoundingClientRect().width;
      const railWidth = rail.getBoundingClientRect().width;
      if (cycleWidth <= railWidth || cycleWidth <= 0) return;
      const duration = (cycleWidth / TICKER_SPEED_PX_PER_SEC) * 1000;
      const anim = track.animate(
        [
          { transform: 'translate3d(0px, 0, 0)' },
          { transform: `translate3d(${-cycleWidth}px, 0, 0)` },
        ],
        { duration, iterations: Infinity, easing: 'linear' },
      );
      if (hoveredRef.current) anim.playbackRate = 0;
      animRef.current = anim;
    };

    start();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(start) : null;
    ro?.observe(rail);
    ro?.observe(setEl);

    return () => {
      ro?.disconnect();
      stopAnim();
    };
  }, [quotes, stopAnim]);

  if (quotes.length === 0) return null;

  const renderSet = (suffix: string, ariaHidden: boolean) => (
    <div
      key={suffix}
      ref={ariaHidden ? undefined : setRef}
      className="cm-metals-ticker__set"
      aria-hidden={ariaHidden || undefined}
    >
      {quotes.map((item) => {
        const tone = item.changePct == null || Math.abs(item.changePct) < 0.005
          ? 'cm-tone-neutral'
          : item.changePct > 0
            ? 'cm-tone-good'
            : 'cm-tone-bad';
        const displayLabel = item.labelKey ? t(item.labelKey) : item.label;
        return (
          <button
            key={`${item.symbol}-${suffix}`}
            type="button"
            tabIndex={ariaHidden ? -1 : 0}
            className="cm-metals-ticker__item cm-tabular"
            onClick={onSelectMap}
            title={`${item.symbol} — ${displayLabel}`}
          >
            <span className="cm-metals-ticker__label">{displayLabel}</span>
            <span className="cm-metals-ticker__price">{formatTickerPrice(item.price, item.symbol, fmt)}</span>
            {item.changePct != null && (
              <span className={clsx('cm-metals-ticker__chg', tone)}>
                {fmt.pct(item.changePct, 1, { signed: true, isRatio: false })}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );

  return (
    <div
      ref={railRef}
      className="cm-metals-ticker"
      role="region"
      aria-label={t('header.metalsTickerAria')}
      onMouseEnter={() => {
        hoveredRef.current = true;
        rampPlayback(0);
      }}
      onMouseLeave={() => {
        hoveredRef.current = false;
        rampPlayback(1);
      }}
      onFocus={() => {
        hoveredRef.current = true;
        rampPlayback(0);
      }}
      onBlur={() => {
        hoveredRef.current = false;
        rampPlayback(1);
      }}
    >
      <div ref={trackRef} className="cm-metals-ticker__track">
        {renderSet('a', false)}
        {renderSet('b', true)}
      </div>
    </div>
  );
});
