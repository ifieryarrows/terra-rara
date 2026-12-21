import React, { useId, useMemo, useState, useEffect, useCallback } from 'react';
import clsx from 'clsx';
import {
  AlertTriangle,
  ArrowDown,
  Filter,
  Radio,
  RefreshCw,
  Search,
} from 'lucide-react';
import { useNewsFeed, useNewsStats, flattenNewsPages } from '../../hooks/useNews';
import { useMarketHeatmap } from '../../hooks/useQueries';
import type { SentimentSummary } from '../../api';
import type { NewsFeedFilters, NewsItem, NewsLabel } from '../../types';
import NewsCard, { type EcosystemTickerQuote } from './NewsCard';
import NewsDetailDrawer from './NewsDetailDrawer';
import { NEWS_SENTIMENT_STYLES } from './newsSentiment';
import { FilterChip } from '../../components/ui/FilterChip';
import { ViewState } from '../../components/ui/ViewState';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeEventType, localizeSentimentLabel } from '../../i18n/domain';
import { RefreshButton } from '../../components/ui/RefreshButton';
import './news.css';

const SENTIMENT_ORDER: readonly NewsLabel[] = ['BULLISH', 'BEARISH', 'NEUTRAL'];

const SINCE_OPTIONS = [
  { id: 24, labelKey: 'news.win24h' as const },
  { id: 48, labelKey: 'news.win48h' as const },
  { id: 96, labelKey: 'news.win4d' as const },
  { id: 168, labelKey: 'news.win7d' as const },
];

const DEFAULT_FILTERS: NewsFeedFilters = {
  limit: 20,
  since_hours: 168,
  label: 'all',
  min_relevance: 0.2,
  channel: 'all',
};

const DEFAULT_MIN_RELEVANCE = DEFAULT_FILTERS.min_relevance ?? 0.2;

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(id);
  }, [value, delayMs]);
  return debounced;
}

const HEATMAP_TO_ECOSYSTEM_ALIAS: Readonly<Record<string, string>> = {
  'DX-Y.NYB': 'DXY',
};

function collectEcosystemQuotes(node: unknown, out: Map<string, EcosystemTickerQuote>): void {
  if (!node || typeof node !== 'object') return;
  const obj = node as Record<string, unknown>;
  if (Array.isArray(obj.children)) {
    for (const child of obj.children) collectEcosystemQuotes(child, out);
    return;
  }
  const sym = typeof obj.name === 'string' ? obj.name : null;
  if (!sym) return;
  if (typeof obj.changePercent === 'number' && Number.isFinite(obj.changePercent)) {
    const quote: EcosystemTickerQuote = {
      changePercent: obj.changePercent,
      price: typeof obj.price === 'number' && Number.isFinite(obj.price) ? obj.price : null,
    };
    out.set(sym, quote);
    const alias = HEATMAP_TO_ECOSYSTEM_ALIAS[sym];
    if (alias) out.set(alias, quote);
  }
}

export interface NewsIntelligencePanelProps {
  sentimentSummary?: SentimentSummary | null;
  copperQuote?: { price?: number | null; changePercent?: number | null } | null;
}

export const NewsIntelligencePanel: React.FC<NewsIntelligencePanelProps> = ({
  sentimentSummary = null,
  copperQuote = null,
}) => {
  const { t, readyLocale, fmt } = usePreferences();
  const filterId = useId();
  const [filters, setFilters] = useState<NewsFeedFilters>(DEFAULT_FILTERS);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [searchDraft, setSearchDraft] = useState('');
  const [minRelevanceDraft, setMinRelevanceDraft] = useState<number>(DEFAULT_MIN_RELEVANCE);
  const [selectedItem, setSelectedItem] = useState<NewsItem | null>(null);

  const hasActiveFilters =
    !!searchDraft ||
    filters.label !== DEFAULT_FILTERS.label ||
    filters.since_hours !== DEFAULT_FILTERS.since_hours ||
    minRelevanceDraft !== DEFAULT_MIN_RELEVANCE ||
    filters.channel !== DEFAULT_FILTERS.channel ||
    !!filters.publisher;

  const resetFilters = useCallback(() => {
    setFilters(DEFAULT_FILTERS);
    setSearchDraft('');
    setMinRelevanceDraft(DEFAULT_MIN_RELEVANCE);
  }, []);

  const debouncedSearch = useDebouncedValue(searchDraft, 300);
  const debouncedMinRelevance = useDebouncedValue(minRelevanceDraft, 180);

  const effectiveFilters = useMemo<NewsFeedFilters>(
    () => ({
      ...filters,
      min_relevance: debouncedMinRelevance,
      search: debouncedSearch || undefined,
    }),
    [filters, debouncedMinRelevance, debouncedSearch],
  );

  const activeWindowHours = effectiveFilters.since_hours ?? 168;
  const activeWindowOpt = SINCE_OPTIONS.find((opt) => opt.id === activeWindowHours);
  const activeWindowLabel = activeWindowOpt ? t(activeWindowOpt.labelKey) : t('news.winHours', { h: activeWindowHours });

  const feed = useNewsFeed(effectiveFilters);
  const stats = useNewsStats(effectiveFilters);
  const heatmapQuery = useMarketHeatmap('market');

  const tickerQuotes = useMemo(() => {
    const map = new Map<string, EcosystemTickerQuote>();
    collectEcosystemQuotes(heatmapQuery?.data, map);
    if (
      copperQuote &&
      typeof copperQuote.changePercent === 'number' &&
      Number.isFinite(copperQuote.changePercent) &&
      !map.has('HG=F')
    ) {
      map.set('HG=F', {
        changePercent: copperQuote.changePercent,
        price: typeof copperQuote.price === 'number' && Number.isFinite(copperQuote.price) ? copperQuote.price : null,
      });
    }
    return map;
  }, [heatmapQuery?.data, copperQuote]);

  const items = useMemo(
    () =>
      flattenNewsPages(feed.data?.pages).sort((a, b) => {
        const timeA = a.published_at ? Date.parse(a.published_at) : Number.NEGATIVE_INFINITY;
        const timeB = b.published_at ? Date.parse(b.published_at) : Number.NEGATIVE_INFINITY;
        return timeB - timeA;
      }),
    [feed.data],
  );
  const totalMatching = feed.data?.pages?.[0]?.total ?? items.length;

  const availableChannels = useMemo(() => {
    const dist = stats.data?.channel_distribution ?? {};
    return Object.keys(dist).filter((k) => dist[k] > 0);
  }, [stats.data]);

  const topPublishers = stats.data?.top_publishers?.slice(0, 6) ?? [];
  const quickPublishers = topPublishers.slice(0, 4);

  const eventEntries = useMemo(() => {
    const dist = stats.data?.event_type_distribution ?? {};
    return Object.entries(dist)
      .filter(([, count]) => count > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
  }, [stats.data?.event_type_distribution]);

  const updateFilter = useCallback(
    <K extends keyof NewsFeedFilters>(key: K, value: NewsFeedFilters[K]) => {
      setFilters((prev) => ({ ...prev, [key]: value }));
    },
    [],
  );

  const pages = feed.data?.pages;
  const priorPageIds = useMemo(() => {
    if (!pages || pages.length < 2) return new Set<number>();
    const ids = new Set<number>();
    for (let i = 0; i < pages.length - 1; i += 1) {
      for (const item of pages[i].items) {
        ids.add(item.id);
      }
    }
    return ids;
  }, [pages]);

  const latestPageHasNewItems = useMemo(() => {
    if (!pages || pages.length < 2) return true;
    return pages[pages.length - 1]?.items.some((item) => !priorPageIds.has(item.id)) ?? false;
  }, [pages, priorPageIds]);

  const canLoadMore = !!feed.hasNextPage && latestPageHasNewItems;
  const handleSelectCard = useCallback((newsItem: NewsItem) => setSelectedItem(newsItem), []);
  const handleCloseDrawer = useCallback(() => setSelectedItem(null), []);

  const isLoading = feed.isLoading && items.length === 0;
  const isRefreshing = feed.isFetching && !feed.isFetchingNextPage;

  const labelDist = stats.data?.label_distribution ?? {};
  const sentimentCounts: Record<NewsLabel, number> = {
    BULLISH: labelDist.BULLISH ?? 0,
    BEARISH: labelDist.BEARISH ?? 0,
    NEUTRAL: labelDist.NEUTRAL ?? 0,
  };
  const totalSentimentCount = sentimentCounts.BULLISH + sentimentCounts.BEARISH + sentimentCounts.NEUTRAL;
  const maxEventCount = eventEntries.reduce((max, [, count]) => Math.max(max, count), 0);

  const indexVal =
    typeof sentimentSummary?.index === 'number' && Number.isFinite(sentimentSummary.index)
      ? Math.max(-1, Math.min(1, sentimentSummary.index))
      : typeof stats.data?.avg_final_score === 'number' && Number.isFinite(stats.data.avg_final_score)
        ? Math.max(-1, Math.min(1, stats.data.avg_final_score))
        : null;
  const contrarianCaution = Boolean(sentimentSummary?.signal_context?.contrarian_caution);
  const catalystClusters = useMemo(
    () => sentimentSummary?.catalyst_radar?.active_clusters ?? [],
    [sentimentSummary?.catalyst_radar?.active_clusters],
  );
  const corroboratedByEvent = useMemo(() => {
    const map = new Map<string, number>();
    for (const cluster of catalystClusters) {
      if (cluster.distinct_sources >= 3 && cluster.event_type) {
        const key = cluster.event_type.toLowerCase();
        const prev = map.get(key) ?? 0;
        if (cluster.distinct_sources > prev) map.set(key, cluster.distinct_sources);
      }
    }
    return map;
  }, [catalystClusters]);
  const indexTone =
    indexVal == null ? 'cm-tone-neutral' : indexVal > 0.1 ? 'cm-tone-good' : indexVal < -0.1 ? 'cm-tone-bad' : 'cm-tone-neutral';
  const indexLabel = indexVal == null
    ? t('common.unavailable')
    : localizeSentimentLabel(
      sentimentSummary?.label ?? (indexVal > 0.1 ? 'Bullish' : indexVal < -0.1 ? 'Bearish' : 'Neutral'),
      readyLocale,
      t,
    );

  const labelOptions: Array<{ id: 'all' | NewsLabel; label: string }> = [
    { id: 'all', label: t('common.all') },
    ...SENTIMENT_ORDER.map((id) => ({
      id,
      label: localizeSentimentLabel(NEWS_SENTIMENT_STYLES[id].text, readyLocale, t),
    })),
  ];

  return (
    <section
      className="cm-news-panel cm-news-split"
      aria-label={t('news.panelAria')}
      data-cm-route-reveal="surface"
    >
      {/* Left 68%: Quartr obsidian hairline News Wire */}
      <div className="cm-news-split__wire">
        <div className="cm-news-wire__header">
          <div>
            <h2 className="cm-display-serif">{t('news.wireTitle')}</h2>
            <p>{t('news.wireSubtitle')}</p>
          </div>

          <div className="cm-news-wire__header-right">
            <div className="cm-news-wire__counts cm-tabular">
              {SENTIMENT_ORDER.map((sentimentKey) => {
                const style = NEWS_SENTIMENT_STYLES[sentimentKey];
                return (
                  <span
                    key={sentimentKey}
                    className={clsx('inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[11px] font-mono', style.chip)}
                    title={`${localizeSentimentLabel(style.text, readyLocale, t)} (${activeWindowLabel})`}
                  >
                    <span className={clsx('leading-none', style.glyphClass)} aria-hidden="true">
                      {style.glyph}
                    </span>
                    <span>{stats.data ? fmt.int(sentimentCounts[sentimentKey]) : '—'}</span>
                  </span>
                );
              })}
            </div>
            <button
              type="button"
              onClick={() => feed.refetch()}
              className="cm-icon-button cm-news-wire__refresh"
              disabled={isRefreshing}
              title={t('news.refreshAria')}
              aria-label={t('news.refreshAria')}
            >
              <RefreshCw size={13} className={clsx(isRefreshing && 'cm-spin')} aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Compact Filter Bar */}
        <div className="cm-news-wire__filters" role="region" aria-label={t('news.filtersRegionAria')}>
          <div className="cm-news-wire__search-row">
            <label className="cm-field cm-news-wire__search-field">
              <span className="sr-only">{t('news.searchSr')}</span>
              <span className="cm-news-wire__search-wrap">
                <Search size={14} aria-hidden="true" />
                <input
                  type="search"
                  value={searchDraft}
                  onChange={(event) => setSearchDraft(event.target.value)}
                  placeholder={t('news.searchPlaceholder')}
                  className="cm-input cm-input--search"
                  aria-label={t('news.searchSr')}
                />
              </span>
            </label>

            <div className="cm-news-wire__windows" role="group" aria-label={t('news.windowAria')}>
              {SINCE_OPTIONS.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={clsx('cm-news-win-btn', filters.since_hours === option.id && 'is-active')}
                  aria-pressed={filters.since_hours === option.id}
                  onClick={() => updateFilter('since_hours', option.id)}
                >
                  {t(option.labelKey)}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setFiltersOpen((value) => !value)}
              className="cm-icon-button cm-news-wire__filter-btn"
              aria-label={t('news.filtersBtnAria')}
              aria-expanded={filtersOpen}
              aria-controls={filterId}
            >
              <Filter size={14} aria-hidden="true" />
            </button>
          </div>

          <div className="cm-news-wire__chips-row">
            <div className="cm-news-publishers" aria-hidden={quickPublishers.length === 0 || undefined}>
              {quickPublishers.map((p) => (
                <FilterChip
                  key={p.publisher}
                  active={filters.publisher === p.publisher}
                  onClick={() =>
                    updateFilter('publisher', filters.publisher === p.publisher ? undefined : p.publisher)
                  }
                  title={t('news.publisherTitle', { name: p.publisher, count: p.count })}
                >
                  {p.publisher}
                </FilterChip>
              ))}
            </div>
            {hasActiveFilters && (
              <button type="button" className="cm-filter-chip cm-news-wire__reset" onClick={resetFilters}>
                {t('news.resetFilters')}{filters.publisher ? ` · ${filters.publisher}` : ''}
              </button>
            )}
          </div>

          <div id={filterId} hidden={!filtersOpen} className="cm-news-wire__drawer">
            <fieldset className="cm-news-filter-group">
              <legend>{t('news.sentiment')}</legend>
              {labelOptions.map((option) => (
                <FilterChip
                  key={option.id}
                  active={filters.label === option.id}
                  onClick={() => updateFilter('label', option.id)}
                >
                  {option.label}
                </FilterChip>
              ))}
            </fieldset>

            <label className="cm-field">
              <span>{t('news.minRelevance')} · {fmt.pct(minRelevanceDraft, 0)}</span>
              <input
                type="range"
                min={0}
                max={0.9}
                step={0.05}
                value={minRelevanceDraft}
                onChange={(event) => setMinRelevanceDraft(Number(event.target.value))}
                className="w-full"
              />
            </label>

            {(availableChannels.length > 1 || (filters.channel && filters.channel !== 'all')) && (
              <fieldset className="cm-news-filter-group">
                <legend>{t('news.channel')}</legend>
                <FilterChip
                  active={!filters.channel || filters.channel === 'all'}
                  onClick={() => updateFilter('channel', 'all')}
                >
                  {t('news.allChannels')}
                </FilterChip>
                {Array.from(
                  new Set([
                    ...availableChannels,
                    ...(filters.channel && filters.channel !== 'all' ? [filters.channel] : []),
                  ]),
                ).map((channel) => (
                  <FilterChip
                    key={channel}
                    active={filters.channel === channel}
                    onClick={() => updateFilter('channel', channel)}
                  >
                    {channel === 'google_news'
                      ? 'Google News'
                      : channel === 'newsapi'
                        ? 'NewsAPI'
                        : channel}
                  </FilterChip>
                ))}
              </fieldset>
            )}
          </div>

          <div className="cm-news-rail-tools cm-news-wire__tools">
            <p className="cm-tabular">
              {items.length > 0 ? (
                <>
                  <span>
                    {fmt.int(items.length)}
                    {feed.data ? ` / ${fmt.int(totalMatching)}` : ''}
                  </span>{' '}
                  {t('news.headlinesWord')} <small>· {t('news.selectRowHint')}</small>
                </>
              ) : (
                <small>{isLoading ? t('news.loadingShort') : t('news.zeroHeadlines')}</small>
              )}
            </p>
            {isRefreshing && items.length > 0 && (
              <p className="cm-news-updating" role="status">
                {t('news.updating')}
              </p>
            )}
          </div>
        </div>

        {/* Quartr obsidian hairline rows */}
        <div
          id={`${filterId}-headlines`}
          className="cm-news-wire__list"
          role="region"
          aria-label={t('news.latestRegionAria')}
        >
          {isLoading && <ViewState kind="loading" title={t('news.loadingHeadlines')} compact />}

          {!isLoading && feed.isError && (
            <ViewState
              kind="error"
              title={t('news.errorHeadlines')}
              description={t('news.errorDesc')}
              action={<RefreshButton onClick={() => feed.refetch()} busy={isRefreshing} label={t('common.retry')} />}
              compact
            />
          )}

          {!isLoading && !feed.isError && items.length === 0 && (
            <ViewState
              kind="empty"
              title={t('news.emptyHeadlines')}
              description={t('news.emptyDesc')}
              action={
                hasActiveFilters && (
                  <button type="button" className="cm-button cm-button--secondary" onClick={resetFilters}>
                    {t('news.showAll')}
                  </button>
                )
              }
              compact
            />
          )}

          {items.length > 0 && (
            <ul className="cm-news-wire__rows">
              {items.map((item) => {
                const evtKey = item.sentiment?.event_type?.toLowerCase() ?? '';
                const corroboratedSources = evtKey ? corroboratedByEvent.get(evtKey) ?? null : null;
                return (
                <li key={item.id}>
                  <NewsCard
                    item={item}
                    selected={selectedItem?.id === item.id}
                    onSelect={handleSelectCard}
                    corroboratedSources={corroboratedSources}
                    tickerQuotes={tickerQuotes}
                  />
                </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="cm-news-more cm-news-more--slot">
          {canLoadMore && items.length > 0 ? (
            <button
              type="button"
              className="cm-news-more-button"
              onClick={() => {
                void feed.fetchNextPage();
              }}
              disabled={feed.isFetchingNextPage}
            >
              {feed.isFetchingNextPage ? (
                <>
                  <RefreshCw size={13} className="cm-spin" aria-hidden="true" /> {t('news.loadingMore')}
                </>
              ) : (
                <>
                  {t('news.loadMore')} <ArrowDown size={13} aria-hidden="true" />
                </>
              )}
            </button>
          ) : feed.hasNextPage && items.length > 0 && !latestPageHasNewItems ? (
            <p className="cm-news-pagination-note" role="status">
              {t('news.noMoreUnique')}
            </p>
          ) : null}
        </div>
      </div>

      {/* Right 32%: Sentiment, Event & Publisher Telemetry Rail */}
      <aside className="cm-news-split__rail" aria-label={t('news.telemetryAria')}>
        <div className="cm-news-telemetry-block">
          <span className="cm-news-telemetry-eyebrow">{t('news.sentiment7d')}</span>
          <div className="cm-news-telemetry-index cm-tabular">
            <strong className={indexTone}>
              {indexVal !== null ? fmt.num(indexVal, 2, { signed: true, useGrouping: false }) : '—'}
            </strong>
            <span className={indexTone}>{indexLabel}</span>
          </div>
          {contrarianCaution && (
            <p className="cm-news-caution" role="note">
              <AlertTriangle size={12} aria-hidden="true" />
              <span>{t('news.contrarianCaution')}</span>
            </p>
          )}
        </div>

        <div className="cm-news-telemetry-block">
          <span className="cm-news-telemetry-eyebrow">{t('news.toneDistribution')} ({activeWindowLabel})</span>
          <ul className="cm-news-dist-list cm-tabular">
            {SENTIMENT_ORDER.map((key) => {
              const count = sentimentCounts[key];
              const pct = totalSentimentCount > 0 ? count / totalSentimentCount : 0;
              const style = NEWS_SENTIMENT_STYLES[key];
              return (
                <li key={key} className="cm-news-dist-row">
                  <div className="cm-news-dist-row__top">
                    <span className={style.glyphClass}>{style.glyph} {localizeSentimentLabel(style.text, readyLocale, t)}</span>
                    <span>{stats.data ? `${fmt.int(count)} (${fmt.pct(pct, 0)})` : '—'}</span>
                  </div>
                  <div className="cm-news-dist-bar" aria-hidden="true">
                    <span
                      className={clsx(
                        'cm-news-dist-bar__fill',
                        key === 'BULLISH' ? 'is-bull' : key === 'BEARISH' ? 'is-bear' : 'is-neu',
                      )}
                      style={{ transform: `scaleX(${Math.max(0.02, pct)})` }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>

        {eventEntries.length > 0 && (
          <div className="cm-news-telemetry-block">
            <span className="cm-news-telemetry-eyebrow">{t('news.eventBreakdown')}</span>
            <ul className="cm-news-kv-list cm-tabular">
              {eventEntries.map(([eventType, count]) => (
                <li key={eventType}>
                  <span className="cm-news-kv-list__name">{localizeEventType(eventType, readyLocale, t)}</span>
                  <div className="cm-news-kv-list__bar" aria-hidden="true">
                    <span style={{ transform: `scaleX(${maxEventCount > 0 ? count / maxEventCount : 0})` }} />
                  </div>
                  <strong>{fmt.int(count)}</strong>
                </li>
              ))}
            </ul>
          </div>
        )}

        {topPublishers.length > 0 && (
          <div className="cm-news-telemetry-block">
            <span className="cm-news-telemetry-eyebrow">{t('news.topPublishers')}</span>
            <ul className="cm-news-pub-list cm-tabular">
              {topPublishers.map((pub) => {
                const isActive = filters.publisher === pub.publisher;
                const avgScore =
                  typeof pub.avg_final_score === 'number' && Number.isFinite(pub.avg_final_score)
                    ? pub.avg_final_score
                    : null;
                return (
                  <li key={pub.publisher}>
                    <button
                      type="button"
                      className={clsx('cm-news-pub-btn', isActive && 'is-active')}
                      onClick={() =>
                        updateFilter('publisher', isActive ? undefined : pub.publisher)
                      }
                    >
                      <span className="truncate">{pub.publisher}</span>
                      <span className="cm-news-pub-meta">
                        <span>{fmt.int(pub.count)}</span>
                        {avgScore !== null && (
                          <em className={avgScore > 0.1 ? 'cm-tone-good' : avgScore < -0.1 ? 'cm-tone-bad' : ''}>
                            {fmt.num(avgScore, 2, { signed: true, useGrouping: false })}
                          </em>
                        )}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        )}

        <div className="cm-news-telemetry-block">
          <span className="cm-news-telemetry-eyebrow">
            <Radio size={11} aria-hidden="true" /> {t('news.activeClusters')}
          </span>
          {catalystClusters.length > 0 ? (
            <ul className="cm-news-cluster-list cm-tabular">
              {catalystClusters.slice(0, 4).map((cluster) => {
                const isCorroborated = cluster.distinct_sources >= 3;
                return (
                <li
                  key={`${cluster.event_type}-${cluster.label}`}
                  className={clsx('cm-news-cluster-item', isCorroborated && 'is-corroborated')}
                >
                  <div className="cm-news-cluster-top">
                    <strong>{cluster.event_type ? localizeEventType(cluster.event_type, readyLocale, t) : cluster.label}</strong>
                    <span className={cluster.direction === 'BULLISH' ? 'cm-tone-good' : 'cm-tone-bad'}>
                      {fmt.pct(cluster.severity_score, 0)}
                    </span>
                  </div>
                  <small>
                    {isCorroborated && (
                      <span className="cm-news-corroborated-badge mr-1.5">
                        {t('news.corroboratedBadge')}
                      </span>
                    )}
                    {t('news.clusterMeta', {
                      sources: fmt.int(cluster.distinct_sources),
                      h24: fmt.int(cluster.article_count_24h),
                      h72: fmt.int(cluster.article_count_72h),
                    })}
                  </small>
                </li>
                );
              })}
            </ul>
          ) : (
            <p className="cm-news-telemetry-empty">{t('news.noClusters')}</p>
          )}
        </div>
      </aside>

      <NewsDetailDrawer item={selectedItem} onClose={handleCloseDrawer} />
    </section>
  );
};

export default NewsIntelligencePanel;
