import { memo, useState } from 'react';
import clsx from 'clsx';
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, Radio, Sparkles } from 'lucide-react';
import { ViewState } from '../../components/ui/ViewState';
import { usePreferences } from '../../contexts/PreferencesContext';
import { useOptionalCuprumDockActions } from '../../contexts/CuprumContext';
import type { CatalystRadar } from '../../api';
import type { CommentaryResponse } from '../../types';

const ASK_CUPRUM_PROMPTS: ReadonlyArray<{ id: string; topic: string; label: string }> = [
  { id: 'drivers', topic: 'drivers', label: "What's driving copper?" },
  { id: 'long-term', topic: 'long-term', label: 'Longer 1M–6M tide' },
  { id: 'catalyst', topic: 'catalyst', label: 'Any supply shocks?' },
  { id: 'worry', topic: 'sense-worry', label: 'Should I worry?' },
];

export interface ResearchBriefPanelProps {
  commentary: CommentaryResponse | null;
  commentaryLoading: boolean;
  commentaryError?: string;
  catalystRadar: CatalystRadar | null;
  onAskCuprum?: (nodeId: string) => void;
}

function sourceBadgeLabel(commentary: CommentaryResponse): string {
  const mode = commentary.generation_mode?.toLowerCase() ?? '';
  const model = commentary.model_name?.toLowerCase() ?? '';
  if (mode === 'deterministic_fallback') return 'Rule Fallback';
  if (model.includes('ifm') || model.includes('k2') || mode === 'ifm_k2') return 'IFM K2';
  if (model.includes('openrouter') || model.includes('nemotron') || model.includes('gemma')) return 'OpenRouter';
  if (mode === 'llm' || mode === 'llm_repaired') return 'AI Synthesis';
  return 'Desk Brief';
}

function stanceToneClass(stance?: string | null): string {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH') return 'cm-tone-good';
  if (norm === 'BEARISH') return 'cm-tone-bad';
  return 'cm-tone-copper';
}

function radarStatusMeta(status: string | undefined): { label: string; tone: string } {
  const norm = status?.toUpperCase() ?? 'QUIET';
  if (norm === 'CATALYST_ACTIVE') return { label: 'CATALYST ACTIVE', tone: 'cm-radar-badge--active' };
  if (norm === 'WATCH') return { label: 'WATCH', tone: 'cm-radar-badge--watch' };
  return { label: 'QUIET', tone: 'cm-radar-badge--quiet' };
}

export const ResearchBriefPanel = memo(function ResearchBriefPanel({
  commentary,
  commentaryLoading,
  commentaryError,
  catalystRadar,
  onAskCuprum,
}: ResearchBriefPanelProps) {
  const { t } = usePreferences();
  const [expanded, setExpanded] = useState(false);
  const dockActions = useOptionalCuprumDockActions();

  const sections = commentary?.sections;
  const synthesisText = sections?.synthesis?.trim() || commentary?.commentary?.trim() || '';
  const opportunities = sections?.opportunities?.filter(Boolean) ?? [];
  const risks = sections?.risks?.filter(Boolean) ?? [];
  const biasWarning = sections?.bias_warning?.trim() || null;

  const radarMeta = radarStatusMeta(catalystRadar?.status);
  const dominant = catalystRadar?.dominant_cluster ?? null;
  const severityPct =
    dominant && typeof dominant.severity_score === 'number' && Number.isFinite(dominant.severity_score)
      ? Math.max(4, Math.min(100, Math.round(dominant.severity_score * 100)))
      : null;
  const extraClusters = (catalystRadar?.active_clusters ?? []).slice(0, 3);

  const hasContent = Boolean(synthesisText || opportunities.length > 0 || risks.length > 0 || catalystRadar);
  const canExpand = synthesisText.length > 220 || opportunities.length > 2 || risks.length > 2;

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
      className={clsx('cm-brief-canvas', expanded && 'is-expanded')}
      aria-label="Desk Research Brief"
      data-cm-route-reveal="surface"
    >
      <div className="cm-brief-canvas__head">
        <div className="cm-brief-canvas__heading">
          <span className="cm-brief-canvas__eyebrow">{t('brief.eyebrow')}</span>
          <h2 className="cm-brief-canvas__title cm-display-serif">
            {commentary?.companion_state?.cuprum_daily?.headline?.trim() || t('brief.title')}
          </h2>
        </div>

        <div className="cm-brief-header-meta">
          {commentary?.ai_stance && (
            <span className={clsx('cm-brief-stance cm-tabular', stanceToneClass(commentary.ai_stance))}>
              {commentary.ai_stance === 'BULLISH' ? '▲ ' : commentary.ai_stance === 'BEARISH' ? '▼ ' : '■ '}
              {commentary.ai_stance}
            </span>
          )}
          {commentary && <span className="cm-brief-source">{sourceBadgeLabel(commentary)}</span>}
          {canExpand && (
            <button
              type="button"
              className="cm-brief-expand-btn"
              aria-expanded={expanded}
              onClick={() => setExpanded((prev) => !prev)}
            >
              {expanded ? <ChevronUp size={13} aria-hidden="true" /> : <ChevronDown size={13} aria-hidden="true" />}
              <span>{expanded ? t('brief.compact') : t('brief.expand')}</span>
            </button>
          )}
        </div>
      </div>

      <div data-testid="research-brief-panel" className={clsx('cm-brief-layout', !expanded && 'cm-brief-layout--compact')}>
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
                  <span className="cm-radar-regime">{catalystRadar.headline_regime.replace(/_/g, ' ')}</span>
                )}
                <span className="cm-radar-strip__window cm-tabular">0–{catalystRadar.window_hours || 72}h</span>
              </div>
              <div className="cm-radar-strip__right">
                {extraClusters.length > 0 && (
                  <div className="cm-radar-clusters" aria-label="Active catalyst clusters">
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
                        <span>{cluster.label}</span>
                        <small className="cm-tabular">{cluster.article_count_72h}</small>
                      </span>
                    ))}
                  </div>
                )}
                {dominant && severityPct != null && (
                  <div className="cm-radar-severity cm-tabular">
                    <span>Severity {severityPct}%</span>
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
                <strong>{dominant.label}</strong> ({dominant.distinct_sources} sources / {dominant.article_count_24h} in 24h ·{' '}
                {dominant.article_count_72h} in 72h)
                {catalystRadar.cone_warning_message ? ` — ${catalystRadar.cone_warning_message}` : ''}
              </p>
            ) : (
              <p className="cm-radar-strip__body cm-radar-strip__body--quiet">
                {t('brief.quietRadar')} {catalystRadar.window_hours || 72}h.
              </p>
            )}

            {catalystRadar.exhaustion_warning && catalystRadar.exhaustion_message && (
              <p className="cm-radar-strip__exhaustion">
                <AlertTriangle size={12} aria-hidden="true" />
                <span>{catalystRadar.exhaustion_message}</span>
              </p>
            )}
          </div>
        )}

        {commentaryLoading && !commentary ? (
          <ViewState
            kind="loading"
            title="Synthesizing desk brief"
            description="Loading institutional commentary and catalyst context."
            compact
          />
        ) : !hasContent ? (
          <ViewState
            kind={commentaryError ? 'error' : 'empty'}
            title={commentaryError ? 'Research brief unavailable' : 'No research brief published yet'}
            description={
              commentaryError
                ? 'Commentary could not be retrieved right now. Quantitative forecast views remain live.'
                : 'Institutional synthesis will appear after the next worker refresh.'
            }
            compact
          />
        ) : (
          <div className="cm-brief-content">
            {synthesisText && (
              <div className="cm-brief-synthesis">
                <p>{synthesisText}</p>
              </div>
            )}

            {biasWarning && (
              <div className="cm-brief-warning" role="note">
                <AlertTriangle size={13} aria-hidden="true" />
                <span>{biasWarning}</span>
              </div>
            )}

            {(opportunities.length > 0 || risks.length > 0) && (
              <div className="cm-brief-columns">
                {opportunities.length > 0 && (
                  <section className="cm-brief-col cm-brief-col--opp" aria-label="Opportunities">
                    <h3>
                      <CheckCircle2 size={13} aria-hidden="true" />
                      <span>Opportunities</span>
                    </h3>
                    <ul>
                      {opportunities.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </section>
                )}
                {risks.length > 0 && (
                  <section className="cm-brief-col cm-brief-col--risk" aria-label="Key Risks">
                    <h3>
                      <AlertTriangle size={13} aria-hidden="true" />
                      <span>Key Risks</span>
                    </h3>
                    <ul>
                      {risks.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>
            )}
          </div>
        )}

        {/* Ask Cuprum prompt pills wired directly to cuprum_daily dialogue topics */}
        <div className="cm-brief-prompts" role="group" aria-label="Ask Cuprum">
          {ASK_CUPRUM_PROMPTS.map((prompt) => (
            <button
              key={prompt.id}
              type="button"
              className="cm-ask-cuprum-pill"
              onClick={() => handlePromptClick(prompt.topic)}
            >
              <Sparkles size={11} aria-hidden="true" />
              <span>Ask Cuprum: {prompt.label}</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
});
