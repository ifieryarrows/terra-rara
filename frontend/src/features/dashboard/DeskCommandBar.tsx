import { memo, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import clsx from 'clsx';
import { Palette, RefreshCw, Search } from 'lucide-react';
import { THEME_OPTIONS, usePreferences } from '../../contexts/PreferencesContext';
import { MetalsTickerStrip } from './MetalsTickerStrip';
import type { DeskTabKey } from './deskCommands';
import type { TranslationKey } from '../../i18n/translations';

export interface DeskQuoteComparison {
  delta: number;
  percent: number;
  tone: 'positive' | 'negative' | 'neutral' | string;
}

export type OverviewStreamLens = 'all' | 'forecast' | 'long-term' | 'xai' | 'news' | 'map';

export const DESK_TABS: ReadonlyArray<{ value: DeskTabKey; labelKey: TranslationKey }> = [
  { value: 'desk', labelKey: 'tab.desk' },
  { value: 'macro', labelKey: 'tab.macro' },
  { value: 'news', labelKey: 'tab.news' },
  { value: 'map', labelKey: 'tab.map' },
];

export interface DeskCommandBarProps {
  symbol: string;
  quotePrice: number | null;
  latestHistoryPrice: number | null;
  livePrice: number | null;
  quoteChange: DeskQuoteComparison | null;
  stressValue: string;
  stressBadge: string;
  stressTooltip?: string;
  stressTone: 'good' | 'bad' | 'copper' | 'neutral';
  referenceDate: string | null;
  activeTab: DeskTabKey;
  onTabChange: (next: DeskTabKey) => void;
  onOpenPalette?: () => void;
  isRefreshing: boolean;
  onRefresh: () => void;
}

export const DeskCommandBar = memo(function DeskCommandBar({
  symbol,
  quotePrice,
  latestHistoryPrice,
  livePrice,
  quoteChange,
  stressValue,
  stressBadge,
  stressTooltip,
  stressTone,
  referenceDate,
  activeTab,
  onTabChange,
  onOpenPalette,
  isRefreshing,
  onRefresh,
}: DeskCommandBarProps) {
  const { theme, locale, readyLocale, setTheme, setLocale, prefetchLocale, t, fmt } = usePreferences();
  const nextLocale = locale === 'en' ? 'tr' : 'en';
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [themeOpen, setThemeOpen] = useState(false);
  const themeMenuRef = useRef<HTMLDivElement>(null);

  const statusLabel = livePrice != null ? t('header.live') : latestHistoryPrice != null ? t('header.settled') : t('header.pending');

  useEffect(() => {
    if (!themeOpen) return;
    const onDocDown = (event: MouseEvent) => {
      if (themeMenuRef.current && !themeMenuRef.current.contains(event.target as Node)) {
        setThemeOpen(false);
      }
    };
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') setThemeOpen(false);
    };
    document.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [themeOpen]);

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, currentIndex: number) => {
    let targetIndex: number | undefined;
    if (event.key === 'ArrowRight') {
      targetIndex = (currentIndex + 1) % DESK_TABS.length;
    } else if (event.key === 'ArrowLeft') {
      targetIndex = (currentIndex - 1 + DESK_TABS.length) % DESK_TABS.length;
    } else if (event.key === 'Home') {
      targetIndex = 0;
    } else if (event.key === 'End') {
      targetIndex = DESK_TABS.length - 1;
    }
    if (targetIndex === undefined) return;
    event.preventDefault();
    const target = DESK_TABS[targetIndex];
    if (!target) return;
    tabRefs.current[targetIndex]?.focus();
    onTabChange(target.value);
  };

  return (
    <header className="cm-entity-header" data-cm-route-reveal="surface">
      {/* Row 1: Entity identity, spot quote, search trigger, scrolling metals ticker, Market Stress pill, EN/TR, Theme & Refresh */}
      <div className="cm-entity-row-1">
        <div className="cm-entity-identity">
          <div className="cm-entity-title-group">
            <h1 className="cm-entity-title cm-display-serif">{t('header.entityTitle')}</h1>
            <span className="cm-entity-ticker">{symbol} · USD/lb</span>
          </div>

          <div className="cm-entity-spot cm-tabular" aria-label={t('header.spotQuoteAria')}>
            <strong className="cm-entity-price">
              {quotePrice != null ? fmt.price(quotePrice, 4) : '—'}
            </strong>
            {quoteChange ? (
              <span
                className={clsx(
                  'cm-entity-delta',
                  quoteChange.tone === 'positive'
                    ? 'cm-tone-good'
                    : quoteChange.tone === 'negative'
                      ? 'cm-tone-bad'
                      : 'cm-tone-neutral',
                )}
              >
                <span aria-hidden="true">
                  {quoteChange.tone === 'positive' ? '▲' : quoteChange.tone === 'negative' ? '▼' : '■'}
                </span>{' '}
                {fmt.pct(quoteChange.percent, 2, { signed: true, isRatio: false })}
              </span>
            ) : null}
            <span
              className={clsx(
                'cm-entity-beacon',
                livePrice != null ? 'is-live' : 'is-settled',
              )}
              title={livePrice != null ? t('header.liveQuoteTitle') : t('header.settledCloseTitle')}
            >
              <i aria-hidden="true" />
              {statusLabel}
            </span>
          </div>
        </div>

        <button
          type="button"
          className="cm-entity-search"
          onClick={onOpenPalette}
          aria-label={t('header.searchAria')}
          title={t('header.searchTitle')}
        >
          <Search size={13} aria-hidden="true" />
          <span className="cm-entity-search__text">{t('header.search')}</span>
          <kbd className="cm-entity-search__kbd">/</kbd>
        </button>

        <div className="cm-entity-summary-actions">
          <MetalsTickerStrip onSelectMap={() => onTabChange('map')} />

          <button
            type="button"
            className={clsx(
              'cm-stress-pill',
              stressTone === 'good'
                ? 'is-good'
                : stressTone === 'bad'
                  ? 'is-bad'
                  : stressTone === 'copper'
                    ? 'is-elevated'
                    : 'is-neutral',
            )}
            aria-label={t('header.stressAria')}
            title={stressTooltip ?? t('header.stress')}
            onClick={() => onTabChange('desk')}
          >
            <i className="cm-stress-pill__dot" aria-hidden="true" />
            <small>{t('header.stress')}</small>
            <strong className="cm-tabular">
              {stressValue}
              {stressBadge && stressBadge !== 'RISK' ? ` · ${stressBadge}` : ''}
            </strong>
          </button>

          <button
            type="button"
            className="cm-pref-lang"
            onClick={() => setLocale(nextLocale)}
            onMouseEnter={() => prefetchLocale(nextLocale)}
            onFocus={() => prefetchLocale(nextLocale)}
            aria-label={t('header.langAria')}
            title={locale === 'en' ? t('common.switchToTr') : t('common.switchToEn')}
          >
            {fmt.upper(readyLocale)}
          </button>

          <div ref={themeMenuRef} className="cm-theme-menu">
            <button
              type="button"
              className="cm-entity-refresh"
              onClick={() => setThemeOpen((prev) => !prev)}
              aria-expanded={themeOpen}
              aria-haspopup="menu"
              aria-label={t('header.themeAria')}
              title={t('header.themeMenu')}
            >
              <Palette size={14} aria-hidden="true" />
            </button>
            {themeOpen && (
              <div className="cm-theme-popover" role="menu" aria-label={t('header.themeMenu')}>
                {THEME_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    role="menuitemradio"
                    aria-checked={theme === opt.id}
                    className={clsx('cm-theme-popover__item', theme === opt.id && 'is-active')}
                    onClick={() => {
                      setTheme(opt.id);
                      setThemeOpen(false);
                    }}
                  >
                    <span className="cm-theme-swatch" style={{ background: opt.swatch }} aria-hidden="true" />
                    <span>{t(opt.labelKey)}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            className="cm-entity-refresh"
            onClick={onRefresh}
            disabled={isRefreshing}
            aria-label={t('header.refreshAria')}
            title={t('header.refreshTitle')}
          >
            <RefreshCw size={14} className={isRefreshing ? 'cm-spin' : undefined} aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Row 2: Crisp underline analytical tabs */}
      <div className="cm-entity-row-2">
        <div className="cm-entity-tabs" role="tablist" aria-label={t('tabs.aria')}>
          {DESK_TABS.map((tab, index) => {
            const isSelected = activeTab === tab.value;
            return (
              <button
                key={tab.value}
                ref={(el) => {
                  tabRefs.current[index] = el;
                }}
                type="button"
                role="tab"
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                className={clsx('cm-entity-tab', isSelected && 'is-active')}
                onClick={() => onTabChange(tab.value)}
                onKeyDown={(event) => handleTabKeyDown(event, index)}
              >
                {t(tab.labelKey)}
              </button>
            );
          })}
        </div>

        {referenceDate && (
          <span className="cm-entity-refdate">{t('header.refPrefix')} {referenceDate} UTC</span>
        )}
      </div>
    </header>
  );
});
