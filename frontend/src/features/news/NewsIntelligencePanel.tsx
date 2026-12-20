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
import type { SentimentSummary } from '../../api';
import type { NewsFeedFilters, NewsItem, NewsLabel } from '../../types';
import NewsCard from './NewsCard';
import NewsDetailDrawer from './NewsDetailDrawer';
import { NEWS_SENTIMENT_STYLES } from './newsSentiment';
import { FilterChip } from '../../components/ui/FilterChip';
import { ViewState } from '../../components/ui/ViewState';
import { usePreferences } from '../../contexts/PreferencesContext';
import { RefreshButton } from '../../components/ui/RefreshButton';
import './news.css';

const SENTIMENT_ORDER: readonly NewsLabel[] = ['BULLISH', 'BEARISH', 'NEUTRAL'];

const LABEL_OPTIONS: Array<{ id: 'all' | NewsLabel; label: string }> = [
  { id: 'all', label: 'All' },
  ...SENTIMENT_ORDER.map((id) => ({
    id,
    label: NEWS_SENTIMENT_STYLES[id].text,
  })),
];

const SINCE_OPTIONS = [
  { id: 24, label: '24h' },
  { id: 48, label: '48h' },
  { id: 96, label: '4d' },
  { id: 168, label: '7d' },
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

function formatEventLabel(raw: string): string {
  return raw
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

export interface NewsIntelligencePanelProps {
  sentimentSummary?: SentimentSummary | null;
}

export const NewsIntelligencePanel: React.FC<NewsIntelligencePanelProps> = ({
  sentimentSummary = null,
}) => {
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
  const activeWindowLabel =
    SINCE_OPTIONS.find((opt) => opt.id === activeWindowHours)?.label ?? `${activeWindowHours}h`;

  const feed = useNewsFeed(effectiveFilters);
  const stats = useNewsStats(effectiveFilters);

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
  const { t, locale } = usePreferences();
  const tr = locale === 'tr';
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
  const indexLabel = tr
    ? (indexVal == null ? 'Kullanılamıyor' : indexVal > 0.1 ? 'Boğa' : indexVal < -0.1 ? 'Ayı' : 'Nötr')
    : (sentimentSummary?.label ?? (indexVal == null ? 'Unavailable' : indexVal > 0.1 ? 'Bullish' : indexVal < -0.1 ? 'Bearish' : 'Neutral'));

  return (
    <section
      className="cm-news-panel cm-news-split"
      aria-label="News intelligence"
      data-cm-route-reveal="surface"
    >
      {/* Left 68%: Quartr obsidian hairline News Wire */}
      <div className="cm-news-split__wire">
        <div className="cm-news-wire__header">
          <div>
            <h2 className="cm-display-serif">{tr ? 'Bakır Haber Akışı' : 'Copper News Wire'}</h2>
            <p>{tr ? 'Ters kronolojik başlıklar · FinBERT ve LLM skorlama' : 'Reverse-chronological headlines · FinBERT & LLM scoring'}</p>
          </div>

          <div className="cm-news-wire__header-right">
            <div className="cm-news-wire__counts cm-tabular">
              {SENTIMENT_ORDER.map((sentimentKey) => {
                const style = NEWS_SENTIMENT_STYLES[sentimentKey];
                return (
                  <span
                    key={sentimentKey}
                    className={clsx('inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[11px] font-mono', style.chip)}
                    title={`${style.text} (${activeWindowLabel})`}
                  >
                    <span className={clsx('leading-none', style.glyphClass)} aria-hidden="true">
                      {style.glyph}
                    </span>
                    <span>{stats.data ? sentimentCounts[sentimentKey] : '—'}</span>
                  </span>
                );
              })}
            </div>
            <button
              type="button"
              onClick={() => feed.refetch()}
              className="cm-icon-button cm-news-wire__refresh"
              disabled={isRefreshing}
              title="Refresh news feed"
              aria-label="Refresh news feed"
            >
              <RefreshCw size={13} className={clsx(isRefreshing && 'cm-spin')} aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Compact Filter Bar */}
        <div className="cm-news-wire__filters" role="region" aria-label="News filters and headlines">
          <div className="cm-news-wire__search-row">
            <label className="cm-field cm-news-wire__search-field">
              <span className="sr-only">Search headlines</span>
              <span className="cm-news-wire__search-wrap">
                <Search size={14} aria-hidden="true" />
                <input
                  type="search"
                  value={searchDraft}
                  onChange={(event) => setSearchDraft(event.target.value)}
                  placeholder={tr ? 'Şirket, konu veya anahtar kelime ara…' : 'Search company, topic, or keyword…'}
                  className="cm-input cm-input--search"
                  aria-label="Search headlines"
                />
              </span>
            </label>

            <div className="cm-news-wire__windows" role="group" aria-label="Quick time window">
              {SINCE_OPTIONS.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={clsx('cm-news-win-btn', filters.since_hours === option.id && 'is-active')}
                  aria-pressed={filters.since_hours === option.id}
                  onClick={() => updateFilter('since_hours', option.id)}
                >
                  {option.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setFiltersOpen((value) => !value)}
              className="cm-icon-button cm-news-wire__filter-btn"
              aria-label="News filters"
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
                  title={`${p.publisher} (${p.count} articles)`}
                >
                  {p.publisher}
                </FilterChip>
              ))}
            </div>
            {hasActiveFilters && (
              <button type="button" className="cm-filter-chip cm-news-wire__reset" onClick={resetFilters}>
                {tr ? 'Filtreleri sıfırla' : 'Reset filters'}{filters.publisher ? ` · ${filters.publisher}` : ''}
              </button>
            )}
          </div>

          <div id={filterId} hidden={!filtersOpen} className="cm-news-wire__drawer">
            <fieldset className="cm-news-filter-group">
              <legend>{tr ? 'Duyarlılık' : 'Sentiment'}</legend>
              {LABEL_OPTIONS.map((option) => (
                <FilterChip
                  key={option.id}
                  active={filters.label === option.id}
                  onClick={() => updateFilter('label', option.id)}
                >
                  {tr
                    ? (option.id === 'all' ? 'Tümü' : option.id === 'BULLISH' ? 'Boğa' : option.id === 'BEARISH' ? 'Ayı' : 'Nötr')
                    : option.label}
                </FilterChip>
              ))}
            </fieldset>

            <label className="cm-field">
              <span>{tr ? 'Asgari alaka' : 'Minimum relevance'} · {Math.round(minRelevanceDraft * 100)}%</span>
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
                <legend>{tr ? 'Kanal' : 'Channel'}</legend>
                <FilterChip
                  active={!filters.channel || filters.channel === 'all'}
                  onClick={() => updateFilter('channel', 'all')}
                >
                  {tr ? 'Tüm kanallar' : 'All channels'}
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
                    {items.length}
                    {feed.data ? ` / ${totalMatching}` : ''}
                  </span>{' '}
                  {tr ? 'başlık' : 'headlines'} <small>· {tr ? 'FinBERT detayı için satırı seçin' : 'select row for FinBERT breakdown'}</small>
                </>
              ) : (
                <small>{isLoading ? 'Loading headlines…' : '0 headlines'}</small>
              )}
            </p>
            {isRefreshing && items.length > 0 && (
              <p className="cm-news-updating" role="status">
                Updating headlines… Previous results remain visible.
              </p>
            )}
          </div>
        </div>

        {/* Quartr obsidian hairline rows */}
        <div
          id={`${filterId}-headlines`}
          className="cm-news-wire__list"
          role="region"
          aria-label="Latest copper headlines"
        >
          {isLoading && <ViewState kind="loading" title={t('news.loadingHeadlines')} compact />}

          {!isLoading && feed.isError && (
            <ViewState
              kind="error"
              title={t('news.errorHeadlines')}
              description="Check again to retrieve the latest available headlines."
              action={<RefreshButton onClick={() => feed.refetch()} busy={isRefreshing} label="Retry" />}
              compact
            />
          )}

          {!isLoading && !feed.isError && items.length === 0 && (
            <ViewState
              kind="empty"
              title={t('news.emptyHeadlines')}
              description="Try a broader search or reset your filters."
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
              No additional unique headlines are available.
            </p>
          ) : null}
        </div>
      </div>

      {/* Right 32%: Sentiment, Event & Publisher Telemetry Rail */}
      <aside className="cm-news-split__rail" aria-label="Sentiment and catalyst telemetry">
        <div className="cm-news-telemetry-block">
          <span className="cm-news-telemetry-eyebrow">{t('news.sentiment7d')}</span>
          <div className="cm-news-telemetry-index cm-tabular">
            <strong className={indexTone}>
              {indexVal !== null ? `${indexVal >= 0 ? '+' : ''}${indexVal.toFixed(2)}` : '—'}
            </strong>
            <span className={indexTone}>{indexLabel}</span>
          </div>
          {contrarianCaution && (
            <p className="cm-news-caution" role="note">
              <AlertTriangle size={12} aria-hidden="true" />
              <span>{tr ? 'Karşıt görüş uyarısı — başlık duyarlılığı yoğunlaştı.' : 'Contrarian caution — headline sentiment is crowded.'}</span>
            </p>
          )}
        </div>

        <div className="cm-news-telemetry-block">
          <span className="cm-news-telemetry-eyebrow">{tr ? 'Ton Dağılımı' : 'Tone Distribution'} ({activeWindowLabel})</span>
          <ul className="cm-news-dist-list cm-tabular">
            {SENTIMENT_ORDER.map((key) => {
              const count = sentimentCounts[key];
              const pct = totalSentimentCount > 0 ? Math.round((count / totalSentimentCount) * 100) : 0;
              const style = NEWS_SENTIMENT_STYLES[key];
              return (
                <li key={key} className="cm-news-dist-row">
                  <div className="cm-news-dist-row__top">
                    <span className={style.glyphClass}>{style.glyph} {style.text}</span>
                    <span>{stats.data ? `${count} (${pct}%)` : '—'}</span>
                  </div>
                  <div className="cm-news-dist-bar" aria-hidden="true">
                    <span
                      className={clsx(
                        'cm-news-dist-bar__fill',
                        key === 'BULLISH' ? 'is-bull' : key === 'BEARISH' ? 'is-bear' : 'is-neu',
                      )}
                      style={{ transform: `scaleX(${Math.max(0.02, totalSentimentCount > 0 ? count / totalSentimentCount : 0)})` }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>

        {eventEntries.length > 0 && (
          <div className="cm-news-telemetry-block">
            <span className="cm-news-telemetry-eyebrow">{tr ? 'Olay Dağılımı' : 'Event Breakdown'}</span>
            <ul className="cm-news-kv-list cm-tabular">
              {eventEntries.map(([eventType, count]) => (
                <li key={eventType}>
                  <span className="cm-news-kv-list__name">{formatEventLabel(eventType)}</span>
                  <div className="cm-news-kv-list__bar" aria-hidden="true">
                    <span style={{ transform: `scaleX(${maxEventCount > 0 ? count / maxEventCount : 0})` }} />
                  </div>
                  <strong>{count}</strong>
                </li>
              ))}
            </ul>
          </div>
        )}

        {topPublishers.length > 0 && (
          <div className="cm-news-telemetry-block">
            <span className="cm-news-telemetry-eyebrow">{tr ? 'Öne Çıkan Kaynaklar' : 'Top Publishers'}</span>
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
                        <span>{pub.count}</span>
                        {avgScore !== null && (
                          <em className={avgScore > 0.1 ? 'cm-tone-good' : avgScore < -0.1 ? 'cm-tone-bad' : ''}>
                            {avgScore >= 0 ? '+' : ''}
                            {avgScore.toFixed(2)}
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
                    <strong>{cluster.label}</strong>
                    <span className={cluster.direction === 'BULLISH' ? 'cm-tone-good' : 'cm-tone-bad'}>
                      {Math.round(cluster.severity_score * 100)}%
                    </span>
                  </div>
                  <small>
                    {isCorroborated && (
                      <span className="cm-news-corroborated-badge mr-1.5">
                        {t('news.corroboratedBadge')}
                      </span>
                    )}
                    {locale === 'tr'
                      ? `${cluster.distinct_sources} kaynak · 24s ${cluster.article_count_24h} · 72s ${cluster.article_count_72h}`
                      : `${cluster.distinct_sources} sources · ${cluster.article_count_24h} in 24h · ${cluster.article_count_72h} in 72h`}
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
