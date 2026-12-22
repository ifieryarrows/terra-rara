import { memo } from 'react';
import clsx from 'clsx';
import { AlertTriangle, ChevronRight, Radio, Sparkles, Star } from 'lucide-react';
import { ViewState } from '../../components/ui/ViewState';
import { usePreferences } from '../../contexts/PreferencesContext';
import { useOptionalCuprumDockActions } from '../../contexts/CuprumContext';
import { highlightQuantMetrics } from '../../utils/quantHighlight';
import {
  formatCatalystExhaustion,
  formatCatalystWarning,
  localizeEventType,
  localizeHeadlineRegime,
  localizeStance,
} from '../../i18n/domain';
import type { TranslationKey } from '../../i18n/locales/en';
import type { CatalystRadar } from '../../api';
import type { CommentaryResponse } from '../../types';

const ASK_CUPRUM_PROMPTS: ReadonlyArray<{ id: string; topic: string; labelKey: TranslationKey }> = [
  { id: 'drivers', topic: 'drivers', labelKey: 'brief.askDrivers' },
  { id: 'long-term', topic: 'long-term', labelKey: 'brief.askLongTerm' },
  { id: 'catalyst', topic: 'catalyst', labelKey: 'brief.askCatalyst' },
  { id: 'worry', topic: 'sense-worry', labelKey: 'brief.askWorry' },
];

export interface DeskPulseItem {
  id: string;
  label: string;
  value: string;
  tone?: 'good' | 'bad' | 'copper' | 'neutral';
}

export interface ResearchBriefPanelProps {
  commentary: CommentaryResponse | null;
  commentaryLoading: boolean;
  commentaryError?: string;
  catalystRadar: CatalystRadar | null;
  deskPulse?: DeskPulseItem[];
  onAskCuprum?: (nodeId: string) => void;
}

function sourceBadgeLabel(commentary: CommentaryResponse, t: (k: TranslationKey) => string): string {
  const mode = commentary.generation_mode?.toLowerCase() ?? '';
  const model = commentary.model_name?.toLowerCase() ?? '';
  if (mode === 'deterministic_fallback') return t('brief.sourceFallback');
  if (model.includes('ifm') || model.includes('k2') || mode === 'ifm_k2') return 'IFM K2';
  if (model.includes('openrouter') || model.includes('nemotron') || model.includes('gemma')) return 'OpenRouter';
  if (mode === 'llm' || mode === 'llm_repaired') return t('brief.sourceAi');
  return t('brief.sourceDefault');
}

function stanceToneClass(stance?: string | null): string {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH') return 'cm-tone-good';
  if (norm === 'BEARISH') return 'cm-tone-bad';
  return 'cm-tone-copper';
}

function radarStatusMeta(status: string | undefined, t: (k: TranslationKey) => string): { label: string; tone: string } {
  const norm = status?.toUpperCase() ?? 'QUIET';
  if (norm === 'CATALYST_ACTIVE') return { label: t('brief.statusActive'), tone: 'cm-radar-badge--active' };
  if (norm === 'WATCH') return { label: t('brief.statusWatch'), tone: 'cm-radar-badge--watch' };
  return { label: t('brief.statusQuiet'), tone: 'cm-radar-badge--quiet' };
}

function cleanDisplayText(value?: string | null): string {
  const trimmed = typeof value === 'string' ? value.trim() : '';
  if (!trimmed) return '';
  if (
    trimmed.startsWith('{') ||
    /^\[\s*\{/.test(trimmed) ||
    /^\s*\{['"]?(?:RISKS|mood|OPPORTUNITIES|synthesis|drivers_reply)/i.test(trimmed)
  ) {
    return '';
  }
  return trimmed;
}

function inferCuprumTopic(text: string): string {
  const lower = text.toLocaleLowerCase('tr-TR');
  if (/(katalizör|catalyst|force majeure|mücbir|arz kesinti|supply|reko diq|maden|grev|outage|lme stok|warehouse|drawdown)/i.test(lower)) {
    return 'catalyst';
  }
  if (/(uzun vade|120|60d|20d|structural|yapısal|komite|committee|oecd|reel faiz|real yield)/i.test(lower)) {
    return 'long-term';
  }
  if (/(oynaklık|volatil|whipsaw|testere|risk|crowded|kalabalık|reversal|dönüş|şok|shock|range-bound)/i.test(lower)) {
    return 'sense-worry';
  }
  if (/(kuyruk|tail|asimetri|skew|breakout|kırılım|outlook|görünüm|sürge|surge)/i.test(lower)) {
    return 'outlook';
  }
  return 'drivers';
}

export const ResearchBriefPanel = memo(function ResearchBriefPanel({
  commentary,
  commentaryLoading,
  commentaryError,
  catalystRadar,
  deskPulse = [],
  onAskCuprum,
}: ResearchBriefPanelProps) {
  const { readyLocale, t, fmt } = usePreferences();
  const dockActions = useOptionalCuprumDockActions();

  const sections = commentary?.sections;
  const trPayload = readyLocale === 'tr' ? (commentary?.translations?.tr ?? null) : null;
  const trSynthesis = cleanDisplayText(trPayload?.synthesis);
  const trOpportunities = (trPayload?.opportunities ?? []).map(cleanDisplayText).filter(Boolean);
  const trRisks = (trPayload?.risks ?? []).map(cleanDisplayText).filter(Boolean);
  const hasTrSynthesis = Boolean(trSynthesis || trOpportunities.length > 0 || trRisks.length > 0);
  const enSynthesis = cleanDisplayText(sections?.synthesis) || cleanDisplayText(commentary?.commentary);
  const synthesisText = hasTrSynthesis ? trSynthesis : enSynthesis;
  const opportunities = hasTrSynthesis
    ? trOpportunities
    : (sections?.opportunities ?? []).map(cleanDisplayText).filter(Boolean);
  const risks = hasTrSynthesis
    ? trRisks
    : (sections?.risks ?? []).map(cleanDisplayText).filter(Boolean);
  const biasWarning = hasTrSynthesis
    ? (cleanDisplayText(trPayload?.bias_warning) || null)
    : (cleanDisplayText(sections?.bias_warning) || null);
  const showTrPending = readyLocale === 'tr' && !hasTrSynthesis && Boolean(enSynthesis);
  const headlineText =
    cleanDisplayText(trPayload?.headline) ||
    (readyLocale === 'en' ? cleanDisplayText(commentary?.companion_state?.cuprum_daily?.headline) : '') ||
    t('brief.title');

  const radarMeta = radarStatusMeta(catalystRadar?.status, t);
  const dominant = catalystRadar?.dominant_cluster ?? null;
  const severityPct =
    dominant && typeof dominant.severity_score === 'number' && Number.isFinite(dominant.severity_score)
      ? Math.max(4, Math.min(100, Math.round(dominant.severity_score * 100)))
      : null;
  const extraClusters = (catalystRadar?.active_clusters ?? []).slice(0, 3);
  const localizedWarning = formatCatalystWarning(catalystRadar, readyLocale, t);
  const localizedExhaustion = formatCatalystExhaustion(catalystRadar, readyLocale, t);
  const windowUnit = readyLocale === 'tr' ? 'sa' : 'h';

  const hasContent = Boolean(synthesisText || opportunities.length > 0 || risks.length > 0 || catalystRadar);

  const handlePromptClick = (topic: string) => {
    if (onAskCuprum) {
      onAskCuprum(topic);
      return;
    }
    dockActions?.openTopic(topic);
  };

  return (
    <section
      id="research-brief"
      className="cm-brief-canvas"
      aria-label={t('brief.aria')}
      data-cm-route-reveal="surface"
    >
      <div className="cm-brief-canvas__head">
        <div className="cm-brief-canvas__heading">
          <span className="cm-brief-canvas__eyebrow">{t('brief.eyebrow')}</span>
          <h2 className="cm-brief-canvas__title cm-display-serif">
            {headlineText}
          </h2>
        </div>

        <div className="cm-brief-header-meta">
          {commentary?.ai_stance && (
            <span className={clsx('cm-brief-stance cm-tabular', stanceToneClass(commentary.ai_stance))}>
              {commentary.ai_stance === 'BULLISH' ? '▲ ' : commentary.ai_stance === 'BEARISH' ? '▼ ' : '■ '}
              {localizeStance(commentary.ai_stance, readyLocale, t)}
            </span>
          )}
          {commentary && <span className="cm-brief-source">{sourceBadgeLabel(commentary, t)}</span>}
          {showTrPending && <span className="cm-brief-source">{t('brief.trPending')}</span>}
        </div>
      </div>

      <div data-testid="research-brief-panel" className="cm-brief-layout">
        {catalystRadar && (
          <div
            className={clsx(
              'cm-radar-strip cm-radar-strip--inline',
              catalystRadar.cone_override_warning || catalystRadar.exhaustion_warning
                ? 'cm-radar-strip--alert'
                : catalystRadar.status === 'WATCH'
                  ? 'cm-radar-strip--watch'
                  : 'cm-radar-strip--quiet',
            )}
          >
            <div className="cm-radar-strip__head">
              <div className="cm-radar-strip__status">
                <Radio size={13} aria-hidden="true" />
                <span className={clsx('cm-radar-badge', radarMeta.tone)}>{radarMeta.label}</span>
                {catalystRadar.headline_regime && catalystRadar.headline_regime !== 'QUIET' && (
                  <span className="cm-radar-regime">{localizeHeadlineRegime(catalystRadar.headline_regime, readyLocale, t)}</span>
                )}
                <span className="cm-radar-strip__window cm-tabular">0–{catalystRadar.window_hours || 72}{windowUnit}</span>
              </div>
              <div className="cm-radar-strip__right">
                {extraClusters.length > 0 && (
                  <div className="cm-radar-clusters" aria-label={t('brief.clustersAria')}>
                    {extraClusters.map((cluster) => (
                      <span
                        key={`${cluster.event_type}-${cluster.label}`}
                        className={clsx(
                          'cm-radar-cluster-chip',
                          cluster.direction === 'BULLISH'
                            ? 'cm-radar-cluster-chip--bull'
                            : cluster.direction === 'BEARISH'
                              ? 'cm-radar-cluster-chip--bear'
                              : '',
                        )}
                      >
                        <span>{cluster.event_type ? localizeEventType(cluster.event_type, readyLocale, t) : cluster.label}</span>
                        <small className="cm-tabular">{fmt.int(cluster.article_count_72h)}</small>
                      </span>
                    ))}
                  </div>
                )}
                {dominant && severityPct != null && (
                  <div className="cm-radar-severity cm-tabular">
                    <span>{t('brief.severity', { pct: fmt.int(severityPct) })}</span>
                    <div className="cm-radar-severity__track" aria-hidden="true">
                      <span
                        className="cm-radar-severity__fill"
                        style={{ transform: `scaleX(${severityPct / 100})` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>

            {dominant ? (
              <p className="cm-radar-strip__body">
                <strong>{dominant.event_type ? localizeEventType(dominant.event_type, readyLocale, t) : dominant.label}</strong>{' '}
                ({t('brief.clusterCounts', {
                  sources: fmt.int(dominant.distinct_sources),
                  h24: fmt.int(dominant.article_count_24h),
                  h72: fmt.int(dominant.article_count_72h),
                })})
                {localizedWarning ? ` — ${localizedWarning}` : ''}
              </p>
            ) : (
              <p className="cm-radar-strip__body cm-radar-strip__body--quiet">
                {t('brief.quietRadar')} {catalystRadar.window_hours || 72}{windowUnit}.
              </p>
            )}

            {catalystRadar.exhaustion_warning && localizedExhaustion && (
              <p className="cm-radar-strip__exhaustion">
                <AlertTriangle size={12} aria-hidden="true" />
                <span>{localizedExhaustion}</span>
              </p>
            )}
          </div>
        )}

        {commentaryLoading && !commentary ? (
          <ViewState
            kind="loading"
            title={t('brief.loadingTitle')}
            description={t('brief.loadingDesc')}
            compact
          />
        ) : !hasContent ? (
          <ViewState
            kind={commentaryError ? 'error' : 'empty'}
            title={commentaryError ? t('brief.errorTitle') : t('brief.emptyTitle')}
            description={commentaryError ? t('brief.errorDesc') : t('brief.emptyDesc')}
            compact
          />
        ) : (
          <div className="cm-brief-content">
            {(synthesisText || deskPulse.length > 0) && (
              deskPulse.length > 0 ? (
                <div className={clsx('cm-brief-lead-grid', !synthesisText && 'cm-brief-lead-grid--solo')}>
                  {synthesisText && (
                    <div className="cm-brief-synthesis">
                      <p>{highlightQuantMetrics(synthesisText)}</p>
                    </div>
                  )}
                  <dl className="cm-brief-pulse" data-testid="desk-brief-pulse">
                    {deskPulse.map((item) => (
                      <div key={item.id} className="cm-brief-pulse__row">
                        <dt>{item.label}</dt>
                        <dd
                          className={clsx(
                            'cm-tabular',
                            item.tone === 'good'
                              ? 'cm-tone-good'
                              : item.tone === 'bad'
                                ? 'cm-tone-bad'
                                : item.tone === 'copper'
                                  ? 'cm-tone-copper'
                                  : undefined,
                          )}
                        >
                          {item.value}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </div>
              ) : (
                <div className="cm-brief-synthesis">
                  <p>{highlightQuantMetrics(synthesisText)}</p>
                </div>
              )
            )}

            {(opportunities.length > 0 || risks.length > 0) && (
              <div className="cm-brief-columns">
                {opportunities.length > 0 && (
                  <section className="cm-brief-col cm-brief-col--opp" aria-label={t('brief.opportunities')}>
                    <h3>
                      <Star size={12} fill="currentColor" aria-hidden="true" />
                      <span>{t('brief.opportunities')}</span>
                    </h3>
                    <ul className="cm-sws-checks">
                      {opportunities.map((item, idx) => (
                        <li key={idx}>
                          <button
                            type="button"
                            className="cm-sws-check cm-sws-check--reward cm-sws-check-btn"
                            title={t('brief.askCuprumItemAria')}
                            onClick={() => handlePromptClick(inferCuprumTopic(item))}
                          >
                            <Star size={12} className="cm-sws-check__icon" fill="currentColor" aria-hidden="true" />
                            <span>{highlightQuantMetrics(item)}</span>
                            <ChevronRight size={12} className="cm-sws-check__caret" aria-hidden="true" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
                {risks.length > 0 && (
                  <section className="cm-brief-col cm-brief-col--risk" aria-label={t('brief.keyRisks')}>
                    <h3>
                      <AlertTriangle size={12} aria-hidden="true" />
                      <span>{t('brief.keyRisks')}</span>
                    </h3>
                    <ul className="cm-sws-checks">
                      {risks.map((item, idx) => (
                        <li key={idx}>
                          <button
                            type="button"
                            className="cm-sws-check cm-sws-check--risk cm-sws-check-btn"
                            title={t('brief.askCuprumItemAria')}
                            onClick={() => handlePromptClick(inferCuprumTopic(item))}
                          >
                            <AlertTriangle size={12} className="cm-sws-check__icon" aria-hidden="true" />
                            <span>{highlightQuantMetrics(item)}</span>
                            <ChevronRight size={12} className="cm-sws-check__caret" aria-hidden="true" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>
            )}

            {biasWarning && (
              <p className="cm-brief-footnote" role="note">
                <AlertTriangle size={11} aria-hidden="true" />
                <span>{biasWarning}</span>
              </p>
            )}
          </div>
        )}

        {/* Ask Cuprum prompt pills wired directly to cuprum_daily dialogue topics */}
        <div className="cm-brief-prompts" role="group" aria-label={t('brief.askGroupAria')}>
          {ASK_CUPRUM_PROMPTS.map((prompt) => (
            <button
              key={prompt.id}
              type="button"
              className="cm-ask-cuprum-pill"
              onClick={() => handlePromptClick(prompt.topic)}
            >
              <Sparkles size={11} aria-hidden="true" />
              <span>{t('brief.askPrefix', { label: t(prompt.labelKey) })}</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
});
