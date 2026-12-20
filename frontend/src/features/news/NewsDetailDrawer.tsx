import React, { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { X, ExternalLink, Globe, Radio } from 'lucide-react';
import clsx from 'clsx';
import type { NewsItem } from '../../types';
import { usePreferences } from '../../contexts/PreferencesContext';
import { useNewsDetail } from '../../hooks/useNews';
import { NEWS_SENTIMENT_STYLES, normaliseNewsLabel } from './newsSentiment';

interface NewsDetailDrawerProps {
  item: NewsItem | null;
  onClose: () => void;
}

function formatEventType(raw: string | null | undefined): string {
  if (!raw) return '—';
  return raw
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

function ProbBar({ label, value, color }: { label: string; value: number; color: string }) {
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className="cm-news-detail-probability flex items-center gap-2 text-xs font-mono">
      <span className="w-10 text-[var(--cm-muted)] uppercase tracking-wider">{label}</span>
      <div className="cm-news-detail-probability-track flex-1 h-1.5 overflow-hidden">
        <div className={clsx('h-full', color)} style={{ width: `${pct}%` }} />
      </div>
      <span className="w-10 text-right text-[var(--cm-text)]">{pct}%</span>
    </div>
  );
}

export const NewsDetailDrawer: React.FC<NewsDetailDrawerProps> = React.memo(({ item, onClose }) => {
  const { locale } = usePreferences();
  const tr = locale === 'tr';
  const processedId = item?.id ?? null;
  // Fetch a fresh copy when a card is opened — the feed row may be stale,
  // and the detail endpoint is the authoritative source for reasoning text.
  const { data: freshItem } = useNewsDetail(processedId);
  const displayed = freshItem ?? item;
  // The colour of a score follows the article's classification, never the sign
  // of the number: a balanced story must not read as bearish because its
  // score is slightly negative.
  const sentimentLabel = normaliseNewsLabel(displayed?.sentiment?.label);
  const sentimentTone =
    sentimentLabel === 'BULLISH'
      ? 'positive'
      : sentimentLabel === 'BEARISH'
        ? 'negative'
        : 'neutral';
  const panelRef = useRef<HTMLElement>(null);
  const closeRef = useRef(onClose);
  const isOpen = Boolean(item);
  useEffect(() => { closeRef.current = onClose; }, [onClose]);

  useEffect(() => {
    if (!isOpen) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    panelRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { e.preventDefault(); closeRef.current(); }
      if (e.key !== 'Tab') return;
      const nodes = panelRef.current?.querySelectorAll<HTMLElement>('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]');
      if (!nodes?.length) { e.preventDefault(); return; }
      const first = nodes[0];
      const last = nodes[nodes.length - 1];
      if (e.shiftKey && (document.activeElement === first || document.activeElement === panelRef.current)) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.body.style.overflow = previousOverflow;
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [isOpen]);

  const content = (
    <AnimatePresence>
      {item && displayed && (
        <>
          <motion.div
            key="news-drawer-backdrop"
            className="cm-news-detail-backdrop fixed inset-0 z-[60]"
            aria-hidden="true"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            ref={panelRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="news-drawer-title"
            tabIndex={-1}
            key="news-drawer-panel"
            className="cm-news-detail-drawer fixed top-0 right-0 bottom-0 z-[70] w-full sm:w-[500px] overflow-y-auto"
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ type: 'spring', damping: 28, stiffness: 260 }}
          >
            <div className="cm-news-detail-header sticky top-0 z-10 flex items-center justify-between">
              <div id="news-drawer-title" className="flex items-center gap-2">
                <Radio size={14} aria-hidden="true"/><span>{tr ? 'HABER İSTİHBARATI' : 'NEWS INTELLIGENCE'}</span>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="min-h-11 min-w-11 grid place-items-center rounded-lg text-[var(--cm-muted)] hover:text-[var(--cm-text)] hover:bg-[var(--cm-surface-raised)] transition-colors"
                aria-label={tr ? 'Kapat' : 'Close'}
              >
                <X size={16} />
              </button>
            </div>

            <div className="cm-news-detail-body">
              <div className="cm-news-detail-meta flex items-center gap-2 flex-wrap text-xs font-mono">
                <span className="cm-news-detail-publisher inline-flex items-center gap-1">
                  <Globe size={10} aria-hidden="true"/>
                  {displayed.publisher ?? (tr ? 'Bilinmeyen kaynak' : 'Unknown publisher')}
                </span>
                <span className="cm-news-detail-channel tracking-wider uppercase">
                  {displayed.channel}
                </span>
                {displayed.language && (
                  <span className="cm-news-detail-language uppercase">
                    {displayed.language}
                  </span>
                )}
                {displayed.published_at && (
                  <span>
                    {new Date(displayed.published_at).toLocaleString(tr ? 'tr-TR' : 'en-US', {
                      month: 'short',
                      day: 'numeric',
                      hour: '2-digit',
                      minute: '2-digit',
                      hour12: false,
                    })}
                  </span>
                )}
              </div>

              <h2 className="cm-news-detail-title">{displayed.title}</h2>

              {displayed.description && (
                <p className="cm-news-detail-description">
                  {displayed.description}
                </p>
              )}

              {displayed.sentiment && (
                <div className="cm-news-detail-sentiment space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs uppercase tracking-widest text-[var(--cm-muted)] font-semibold">
                      {tr ? 'Duyarlılık' : 'Sentiment'}
                    </span>
                    <span
                      className={clsx(
                        'cm-news-detail-sentiment-tag text-xs font-mono tracking-wider uppercase',
                        NEWS_SENTIMENT_STYLES[sentimentLabel].drawerTag,
                      )}
                    >
                      {displayed.sentiment.label ?? 'NEUTRAL'}
                    </span>
                  </div>

                  <div className="cm-news-detail-stats grid grid-cols-2 gap-3 text-xs font-mono">
                    <Stat label={tr ? 'Nihai skor' : 'Final score'} value={displayed.sentiment.final_score} signed tone={sentimentTone} />
                    <Stat label={tr ? 'LLM etkisi' : 'LLM impact'} value={displayed.sentiment.impact_score_llm} signed tone={sentimentTone} />
                    <Stat label={tr ? 'Güven' : 'Confidence'} value={displayed.sentiment.confidence} percent />
                    <Stat label={tr ? 'Alaka' : 'Relevance'} value={displayed.sentiment.relevance} percent />
                  </div>

                  <div className="text-xs font-mono text-[var(--cm-muted)] flex items-center justify-between">
                    <span>{tr ? 'Olay türü' : 'Event type'}</span>
                    <span className="text-[var(--cm-text)]">{formatEventType(displayed.sentiment.event_type)}</span>
                  </div>

                  {displayed.sentiment.finbert && (
                    <div className="cm-news-detail-probabilities space-y-1.5 pt-2">
                      <div className="text-xs uppercase tracking-widest text-[var(--cm-muted)] mb-1">
                        {tr ? 'FinBERT olasılıkları' : 'FinBERT probabilities'}
                      </div>
                      <ProbBar label={tr ? 'Poz' : 'Pos'} value={displayed.sentiment.finbert.pos} color="bg-[#74c7a9]/80" />
                      <ProbBar label={tr ? 'Nötr' : 'Neu'} value={displayed.sentiment.finbert.neu} color="bg-[#dda174]/70" />
                      <ProbBar label={tr ? 'Neg' : 'Neg'} value={displayed.sentiment.finbert.neg} color="bg-[#db8296]/80" />
                    </div>
                  )}

                  {displayed.sentiment.reasoning && (
                    <div className="cm-news-detail-rationale pt-3">
                      <div className="text-xs uppercase tracking-widest text-[var(--cm-muted)] mb-1">
                        {tr ? 'LLM gerekçesi' : 'LLM rationale'}
                      </div>
                      <p className="text-xs text-[var(--cm-text)] leading-relaxed whitespace-pre-wrap">
                        {displayed.sentiment.reasoning}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {displayed.url && (
                <a
                  href={displayed.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="cm-news-detail-source inline-flex items-center gap-2"
                >
                  {tr ? 'Haberi kaynağında oku' : 'Read full article'}
                  <ExternalLink size={14} />
                </a>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
  return typeof document !== 'undefined' ? createPortal(content, document.body) : content;
});

NewsDetailDrawer.displayName = 'NewsDetailDrawer';

function Stat({
  label,
  value,
  signed = false,
  percent = false,
  tone,
}: {
  label: string;
  value: number | null | undefined;
  signed?: boolean;
  percent?: boolean;
  /** Colour follows the classification, never the sign of the number. */
  tone?: 'positive' | 'negative' | 'neutral';
}) {
  let display = '—';
  let toneClass = 'text-[var(--cm-text)]';
  if (typeof value === 'number' && Number.isFinite(value)) {
    if (percent) {
      display = `${Math.round(value * 100)}%`;
    } else if (signed) {
      display = value >= 0 ? `+${value.toFixed(3)}` : value.toFixed(3);
    } else {
      display = value.toFixed(3);
    }
  }
  if (tone === 'positive') toneClass = 'cm-tone-good';
  else if (tone === 'negative') toneClass = 'cm-tone-bad';
  else if (tone === 'neutral') toneClass = 'text-[var(--cm-muted)]';
  return (
    <div className="cm-news-detail-stat">
      <div className="text-xs uppercase tracking-widest">{label}</div>
      <div className={clsx('text-sm', toneClass)}>{display}</div>
    </div>
  );
}

export default NewsDetailDrawer;
