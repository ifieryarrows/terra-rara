import React from 'react';
import clsx from 'clsx';
import { Activity, Building2, ChevronRight, Globe, Package, Radio, Zap } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeEventType, localizeSentimentLabel } from '../../i18n/domain';
import type { Locale, TranslationKey } from '../../i18n/translations';
import type { NewsItem } from '../../types';
import { highlightQuantMetrics } from '../../utils/quantHighlight';
import { NEWS_SENTIMENT_STYLES, normaliseNewsLabel } from './newsSentiment';
import { resolveLocalizedNews } from './newsLocalization';

export interface EcosystemTickerQuote {
  changePercent: number;
  price?: number | null;
}

interface NewsCardProps {
  item: NewsItem;
  onSelect: (item: NewsItem) => void;
  selected?: boolean;
  corroboratedSources?: number | null;
  tickerQuotes?: ReadonlyMap<string, EcosystemTickerQuote> | null;
}

const CHANNEL_LABELS: Record<string, string> = {
  google_news: 'GN',
  newsapi: 'NA',
};

const ECOSYSTEM_TICKER_PATTERNS: ReadonlyArray<{ ticker: string; re: RegExp }> = [
  { ticker: 'HG=F', re: /\b(?:hg=f|comex\s+copper|copper\s+futures)\b/i },
  { ticker: 'LME', re: /\blme\b/i },
  { ticker: 'FCX', re: /\b(?:fcx|freeport(?:-mcmoran)?)\b/i },
  { ticker: 'SCCO', re: /\b(?:scco|southern\s+copper)\b/i },
  { ticker: 'BHP', re: /\bbhp\b/i },
  { ticker: 'RIO', re: /\b(?:rio\s+tinto|\brio\b)\b/i },
  { ticker: 'TECK', re: /\bteck\b/i },
  { ticker: 'COPX', re: /\bcopx\b/i },
  { ticker: 'DXY', re: /\b(?:dxy|dollar\s+index|us\s+dollar)\b/i },
  { ticker: 'CNH', re: /\b(?:yuan|cnh|pboc)\b/i },
];

function extractEcosystemTickers(title: string, reasoning: string | null): string[] {
  const haystack = `${title} ${reasoning ?? ''}`;
  const matched: string[] = [];
  for (const spec of ECOSYSTEM_TICKER_PATTERNS) {
    if (spec.re.test(haystack)) {
      matched.push(spec.ticker);
      if (matched.length >= 4) break;
    }
  }
  return matched;
}

function catalystBadgeMeta(
  rawEvent: string | null | undefined,
  locale: Locale,
  t: (k: TranslationKey) => string,
): {
  label: string;
  toneClass: string;
  Icon: typeof Zap;
} | null {
  if (!rawEvent) return null;
  const key = rawEvent.toLowerCase();
  if (key.includes('supply') || key.includes('mine') || key.includes('disruption') || key.includes('strike')) {
    return { label: t('event.badge.supply'), toneClass: 'cm-cat-badge--supply', Icon: Zap };
  }
  if (key.includes('tariff') || key.includes('trade') || key.includes('sanction') || key.includes('policy')) {
    return { label: t('event.badge.policy'), toneClass: 'cm-cat-badge--policy', Icon: Building2 };
  }
  if (key.includes('inventory') || key.includes('warehouse') || key.includes('stock')) {
    return { label: t('event.badge.inventory'), toneClass: 'cm-cat-badge--inventory', Icon: Package };
  }
  if (key.includes('china') || key.includes('stimulus') || key.includes('demand') || key.includes('pmi')) {
    return { label: t('event.badge.demand'), toneClass: 'cm-cat-badge--demand', Icon: Globe };
  }
  if (key.includes('fx') || key.includes('rate') || key.includes('fed') || key.includes('macro')) {
    return { label: t('event.badge.macro'), toneClass: 'cm-cat-badge--macro', Icon: Activity };
  }
  return { label: localizeEventType(rawEvent, locale, t), toneClass: 'cm-cat-badge--default', Icon: Activity };
}

export const NewsCard: React.FC<NewsCardProps> = React.memo(({
  item,
  onSelect,
  selected = false,
  corroboratedSources = null,
  tickerQuotes = null,
}) => {
  const { readyLocale, t, fmt } = usePreferences();
  const sentiment = item.sentiment;
  const label = normaliseNewsLabel(sentiment?.label);
  const style = NEWS_SENTIMENT_STYLES[label];
  const sentimentText = localizeSentimentLabel(style.text, readyLocale, t);
  const relevanceRatio = Math.max(0, Math.min(1, sentiment?.relevance ?? 0));
  const relevancePct = fmt.int(Math.round(relevanceRatio * 100));
  const confidenceRatio = Math.max(0, Math.min(1, sentiment?.confidence ?? 0));
  const confidencePctText = fmt.pct(confidenceRatio, 0);
  const impactScore =
    typeof sentiment?.impact_score_llm === 'number' && Number.isFinite(sentiment.impact_score_llm)
      ? sentiment.impact_score_llm
      : null;
  const impactAbsRatio = impactScore !== null ? Math.max(0.08, Math.min(1, Math.abs(impactScore))) : 0;
  const channelCode = CHANNEL_LABELS[item.channel] ?? item.channel?.slice(0, 2).toUpperCase() ?? '';
  const rawReasoning = sentiment?.reasoning?.trim() || null;
  const localized = resolveLocalizedNews(item, readyLocale);
  const reasoning = localized.reasoning;
  const catalyst = catalystBadgeMeta(sentiment?.event_type, readyLocale, t);
  // Always match ecosystem tickers against original English copy so ticker regexes stay intact in TR mode.
  const tickers = extractEcosystemTickers(item.title, rawReasoning);
  const isCorroborated = corroboratedSources != null && corroboratedSources >= 3;

  return (
    <button
      type="button"
      onClick={() => onSelect(item)}
      className={clsx(
        'cm-news-card cm-news-wire-row',
        `cm-news-card--${label.toLowerCase()}`,
        isCorroborated && 'cm-news-card--corroborated',
        selected && 'cm-news-card--selected',
      )}
    >
      <div className="cm-news-wire-row__content">
        <div className="cm-news-wire-row__meta cm-tabular">
          <div className="cm-news-wire-row__source">
            <span className="truncate" title={item.publisher ?? item.channel}>
              {item.publisher ?? t('news.unknownPublisher')}
            </span>
            {channelCode && (
              <span className="cm-news-card-channel" title={t('news.channelTitle', { channel: item.channel })}>
                {channelCode}
              </span>
            )}
            {catalyst && (
              <span className={clsx('cm-cat-badge', catalyst.toneClass)} title={localizeEventType(sentiment?.event_type, readyLocale, t)}>
                <catalyst.Icon size={10} aria-hidden="true" />
                <span>{catalyst.label}</span>
              </span>
            )}
            {isCorroborated && (
              <span
                className="cm-news-corroborated-badge"
                data-testid="news-corroborated-badge"
                title={t('news.corroboratedTitle', { count: corroboratedSources })}
              >
                <Radio size={9} aria-hidden="true" />
                <span>
                  {t('news.corroboratedCount', { count: corroboratedSources })}
                </span>
              </span>
            )}
          </div>
          <span className="cm-news-wire-row__time">{fmt.relativeTime(item.published_at)}</span>
        </div>

        <p className="cm-news-wire-row__title">{localized.title}</p>

        {reasoning && (
          <p className="cm-news-wire-row__summary" title={reasoning}>
            {highlightQuantMetrics(reasoning)}
          </p>
        )}

        <div className="cm-news-wire-row__footer cm-tabular">
          <div className="cm-news-wire-row__tags">
            <span
              className={clsx(
                'cm-news-card-sentiment inline-flex items-center gap-1 text-[11px] font-mono tracking-wider uppercase px-1.5 py-0.5 rounded-sm',
                style.chip,
              )}
            >
              <span className={clsx('leading-none', style.glyphClass)} aria-hidden="true">
                {style.glyph}
              </span>
              {sentimentText}
            </span>

            {tickers.map((ticker) => {
              const quote = tickerQuotes?.get(ticker);
              const hasChange = quote != null && Number.isFinite(quote.changePercent);
              const changeTone = !hasChange
                ? null
                : Math.abs(quote.changePercent) < 0.005
                  ? 'is-flat'
                  : quote.changePercent > 0
                    ? 'is-bull'
                    : 'is-bear';
              const changeText = hasChange
                ? fmt.pct(quote.changePercent, 1, { signed: true, isRatio: false })
                : null;
              const priceText =
                hasChange && typeof quote.price === 'number' && Number.isFinite(quote.price)
                  ? fmt.num(quote.price, quote.price >= 1000 ? 0 : 2)
                  : null;
              const pillTitle = hasChange
                ? priceText
                  ? `${ticker} · ${priceText} (${changeText})`
                  : `${ticker} ${changeText}`
                : undefined;

              return (
                <span
                  key={ticker}
                  className="cm-news-ticker-pill"
                  data-testid="news-ecosystem-ticker"
                  title={pillTitle}
                >
                  <span className="cm-news-ticker-pill__sym">{ticker}</span>
                  {changeText && (
                    <span
                      className={clsx('cm-news-ticker-pill__chg', changeTone)}
                      data-testid="news-ecosystem-ticker-change"
                    >
                      {changeText}
                    </span>
                  )}
                </span>
              );
            })}

            {sentiment?.scoring_mode === 'deterministic_fallback' && (
              <span
                className="cm-news-wire-row__fallback"
                title={sentiment.fallback_reason || t('news.fallbackDefaultTitle')}
              >
                {t('news.localFallback')}
              </span>
            )}
          </div>

          <div className="cm-news-wire-row__metrics">
            {impactScore !== null && (
              <span
                className={clsx(
                  'cm-news-impact-pill',
                  impactScore > 0.1 ? 'is-bull' : impactScore < -0.1 ? 'is-bear' : 'is-flat',
                )}
                title={t('news.impactTitle', { score: fmt.num(impactScore, 2, { useGrouping: false }) })}
              >
                <span>
                  {fmt.num(impactScore, 2, { signed: true, useGrouping: false })}
                </span>
                <i aria-hidden="true">
                  <u style={{ transform: `scaleX(${impactAbsRatio})` }} />
                </i>
              </span>
            )}
            <span className="cm-news-wire-row__rel" title={t('news.relevanceTitle', { pct: relevancePct })}>
              <span>R</span>
              <i>
                <u style={{ transform: `scaleX(${relevanceRatio})` }} />
              </i>
            </span>
            <span title={t('news.confidenceTitle', { pct: fmt.int(Math.round(confidenceRatio * 100)) })}>{confidencePctText}</span>
          </div>
        </div>
      </div>

      <ChevronRight size={15} className="cm-news-wire-row__chevron" aria-hidden="true" />
    </button>
  );
});

export default NewsCard;
