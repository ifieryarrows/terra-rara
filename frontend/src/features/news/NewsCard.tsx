import React from 'react';
import clsx from 'clsx';
import { Activity, Building2, ChevronRight, Globe, Package, Radio, Zap } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import type { NewsItem } from '../../types';
import { highlightQuantMetrics } from '../../utils/quantHighlight';
import { NEWS_SENTIMENT_STYLES, normaliseNewsLabel } from './newsSentiment';

interface NewsCardProps {
  item: NewsItem;
  onSelect: (item: NewsItem) => void;
  selected?: boolean;
  corroboratedSources?: number | null;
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

function catalystBadgeMeta(rawEvent: string | null | undefined, locale: 'en' | 'tr'): {
  label: string;
  toneClass: string;
  Icon: typeof Zap;
} | null {
  if (!rawEvent) return null;
  const key = rawEvent.toLowerCase();
  if (key.includes('supply') || key.includes('mine') || key.includes('disruption') || key.includes('strike')) {
    return { label: locale === 'tr' ? 'Arz Şoku' : 'Supply Shock', toneClass: 'cm-cat-badge--supply', Icon: Zap };
  }
  if (key.includes('tariff') || key.includes('trade') || key.includes('sanction') || key.includes('policy')) {
    return { label: locale === 'tr' ? 'Politika / Tarife' : 'Policy / Tariff', toneClass: 'cm-cat-badge--policy', Icon: Building2 };
  }
  if (key.includes('inventory') || key.includes('warehouse') || key.includes('stock')) {
    return { label: locale === 'tr' ? 'Stok' : 'Inventory', toneClass: 'cm-cat-badge--inventory', Icon: Package };
  }
  if (key.includes('china') || key.includes('stimulus') || key.includes('demand') || key.includes('pmi')) {
    return { label: locale === 'tr' ? 'Talep / Çin' : 'Demand / China', toneClass: 'cm-cat-badge--demand', Icon: Globe };
  }
  if (key.includes('fx') || key.includes('rate') || key.includes('fed') || key.includes('macro')) {
    return { label: locale === 'tr' ? 'Makro / Kur' : 'Macro / FX', toneClass: 'cm-cat-badge--macro', Icon: Activity };
  }
  const formatted = rawEvent
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
  return { label: formatted, toneClass: 'cm-cat-badge--default', Icon: Activity };
}

function formatRelativeTime(iso: string | null): string {
  if (!iso) return '';
  const ts = new Date(iso).getTime();
  if (Number.isNaN(ts)) return '';
  const diffMs = Date.now() - ts;
  const diffMin = Math.round(diffMs / 60000);
  if (diffMin < 1) return 'just now';
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffH = Math.round(diffMin / 60);
  if (diffH < 24) return `${diffH}h ago`;
  const diffD = Math.round(diffH / 24);
  if (diffD < 7) return `${diffD}d ago`;
  return new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

export const NewsCard: React.FC<NewsCardProps> = React.memo(({
  item,
  onSelect,
  selected = false,
  corroboratedSources = null,
}) => {
  const { locale } = usePreferences();
  const sentiment = item.sentiment;
  const label = normaliseNewsLabel(sentiment?.label);
  const style = NEWS_SENTIMENT_STYLES[label];
  const relevanceRatio = Math.max(0, Math.min(1, sentiment?.relevance ?? 0));
  const relevancePct = Math.round(relevanceRatio * 100);
  const confidencePct = Math.max(0, Math.min(100, Math.round((sentiment?.confidence ?? 0) * 100)));
  const impactScore =
    typeof sentiment?.impact_score_llm === 'number' && Number.isFinite(sentiment.impact_score_llm)
      ? sentiment.impact_score_llm
      : null;
  const impactAbsRatio = impactScore !== null ? Math.max(0.08, Math.min(1, Math.abs(impactScore))) : 0;
  const channelCode = CHANNEL_LABELS[item.channel] ?? item.channel?.slice(0, 2).toUpperCase() ?? '';
  const reasoning = sentiment?.reasoning?.trim() || null;
  const catalyst = catalystBadgeMeta(sentiment?.event_type, locale);
  const tickers = extractEcosystemTickers(item.title, reasoning);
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
              {item.publisher ?? (locale === 'tr' ? 'Bilinmeyen kaynak' : 'Unknown publisher')}
            </span>
            {channelCode && (
              <span className="cm-news-card-channel" title={`Ingestion channel: ${item.channel}`}>
                {channelCode}
              </span>
            )}
            {catalyst && (
              <span className={clsx('cm-cat-badge', catalyst.toneClass)} title={sentiment?.event_type ?? catalyst.label}>
                <catalyst.Icon size={10} aria-hidden="true" />
                <span>{catalyst.label}</span>
              </span>
            )}
            {isCorroborated && (
              <span
                className="cm-news-corroborated-badge"
                data-testid="news-corroborated-badge"
                title={locale === 'tr'
                  ? `Son 24 saatte ${corroboratedSources} bağımsız kaynak tarafından doğrulandı`
                  : `Corroborated by ${corroboratedSources} distinct sources within 24h`}
              >
                <Radio size={9} aria-hidden="true" />
                <span>
                  {locale === 'tr'
                    ? `Doğrulandı · ${corroboratedSources} kaynak`
                    : `Corroborated · ${corroboratedSources} src`}
                </span>
              </span>
            )}
          </div>
          <span className="cm-news-wire-row__time">{formatRelativeTime(item.published_at)}</span>
        </div>

        <p className="cm-news-wire-row__title">{item.title}</p>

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
              {style.text}
            </span>

            {tickers.map((ticker) => (
              <span key={ticker} className="cm-news-ticker-pill" data-testid="news-ecosystem-ticker">
                {ticker}
              </span>
            ))}

            {sentiment?.scoring_mode === 'deterministic_fallback' && (
              <span
                className="cm-news-wire-row__fallback"
                title={sentiment.fallback_reason || 'Model service unavailable'}
              >
                {locale === 'tr' ? 'Yerel yedek' : 'Local fallback'}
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
                title={`LLM impact score ${impactScore.toFixed(2)}`}
              >
                <span>
                  {impactScore >= 0 ? '+' : ''}
                  {impactScore.toFixed(2)}
                </span>
                <i aria-hidden="true">
                  <u style={{ transform: `scaleX(${impactAbsRatio})` }} />
                </i>
              </span>
            )}
            <span className="cm-news-wire-row__rel" title={`Relevance ${relevancePct}%`}>
              <span>R</span>
              <i>
                <u style={{ transform: `scaleX(${relevanceRatio})` }} />
              </i>
            </span>
            <span title={`Confidence ${confidencePct}%`}>{confidencePct}%</span>
          </div>
        </div>
      </div>

      <ChevronRight size={15} className="cm-news-wire-row__chevron" aria-hidden="true" />
    </button>
  );
});

export default NewsCard;
