import { useState } from 'react';
import { useInRouterContext, useSearchParams } from 'react-router-dom';
import '../design/evidence.css';
import { useSystemStatus } from '../hooks/useQueries';
import { usePreferences } from '../contexts/PreferencesContext';
import { localizeSystemStatus } from '../i18n/domain';
import { PageHeader } from '../components/ui/PageHeader';
import { ViewState } from '../components/ui/ViewState';
import { SystemSkeleton } from '../components/skeletons';
import { RefreshButton } from '../components/ui/RefreshButton';
import { SectionHeader } from '../components/ui/SectionHeader';
import { DEFAULT_COPPER_SYMBOL } from '../config/instruments';
import type { HealthResponse } from '../types';
import { PipelineFreshnessTimeline } from '../features/system/PipelineFreshnessTimeline';
import { ChangelogTimeline } from '../features/system/ChangelogTimeline';
import {
  fmtInt,
  fmtIsoDate,
  fmtSeconds,
  fmtTimestamp,
  fmtTimestampUtc,
  isFiniteNum,
} from '../features/evidence/evidence-format';

type Tone = 'good' | 'bad' | 'neutral';

const StatusDot = ({ tone }: { tone: Tone }) => (
  <span
    className={`cm-ev-dot ${
      tone === 'good' ? 'cm-ev-dot--good' : tone === 'bad' ? 'cm-ev-dot--bad' : 'cm-ev-dot--warn'
    }`}
    aria-hidden="true"
  />
);

const Row = ({
  label,
  value,
  tone = 'neutral',
  mono = false,
}: {
  label: string;
  value: React.ReactNode;
  tone?: Tone;
  mono?: boolean;
}) => (
  <div className="cm-status-row">
    <span className="text-sm text-[var(--cm-muted)]">{label}</span>
    <div className="flex items-center gap-2">
      <StatusDot tone={tone} />
      <span className={`${mono ? 'cm-mono ' : ''}cm-tabular text-sm text-[var(--cm-text)]`}>{value}</span>
    </div>
  </div>
);

interface LedgerEntry {
  label: string;
  primary: string;
  secondary?: string;
  tone: Tone;
  statusText: string;
  mono?: boolean;
}

function SystemPageInner({
  view,
  onViewChange,
}: {
  view: 'status' | 'changelog';
  onViewChange: (next: 'status' | 'changelog') => void;
}) {
  const { readyLocale, t, fmt } = usePreferences();
  const { data, isLoading, isError, refetch, isFetching } = useSystemStatus();
  const header = (
    <div className="space-y-4">
      <PageHeader
        eyebrow={t('system.eyebrow')}
        title={t('system.title')}
        description={t('system.desc')}
        actions={
          <>
            {view === 'status' && data?.status && (
              <span
                className={`cm-filter-chip cm-tone-${
                  data.status === 'healthy' ? 'good' : data.status === 'unhealthy' ? 'bad' : 'neutral'
                }`}
              >
                {localizeSystemStatus(data.status, readyLocale, t)}
              </span>
            )}
            {view === 'status' && <RefreshButton onClick={() => refetch()} busy={isFetching} />}
          </>
        }
      />
      <div className="cm-entity-tabs cm-sys-tabs" role="tablist" aria-label={t('system.tabsAria')}>
        <button
          type="button"
          role="tab"
          aria-selected={view === 'status'}
          className={`cm-entity-tab${view === 'status' ? ' is-active' : ''}`}
          onClick={() => onViewChange('status')}
        >
          {t('system.tabStatus')}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={view === 'changelog'}
          className={`cm-entity-tab${view === 'changelog' ? ' is-active' : ''}`}
          onClick={() => onViewChange('changelog')}
        >
          {t('system.tabChangelog')}
        </button>
      </div>
    </div>
  );

  if (view === 'changelog') {
    return (
      <div className="cm-evidence-page space-y-6">
        {header}
        <ChangelogTimeline />
      </div>
    );
  }

  if (isLoading) {
    return <SystemSkeleton header={header} />;
  }

  if (isError || !data) {
    return (
      <div className="cm-evidence-page space-y-6">
        {header}
        <ViewState
          kind="error"
          title={t('system.errTitle')}
          description={t('system.errDesc')}
        />
      </div>
    );
  }

  const d: Partial<HealthResponse> = data;

  const redisTone: Tone = d.redis_ok === true ? 'good' : d.redis_ok === false ? 'bad' : 'neutral';
  const modelTone: Tone = !isFiniteNum(d.models_found) ? 'neutral' : d.models_found > 0 ? 'good' : 'bad';

  const snapshotAge = isFiniteNum(d.last_snapshot_age_seconds) ? d.last_snapshot_age_seconds : null;
  const snapshotTone: Tone =
    snapshotAge === null
      ? 'neutral'
      : snapshotAge < 3600 * 24
        ? 'good'
        : snapshotAge < 3600 * 36
          ? 'neutral'
          : 'bad';

  const pipelineTone: Tone =
    d.last_pipeline_status === 'ok'
      ? 'good'
      : d.last_pipeline_status === 'stale' || d.last_pipeline_status === 'failed'
        ? 'bad'
        : 'neutral';

  const stalenessDays = isFiniteNum(d.price_bar_staleness_days) ? d.price_bar_staleness_days : null;
  const priceBarTone: Tone =
    stalenessDays === null ? 'neutral' : stalenessDays <= 2 ? 'good' : stalenessDays <= 4 ? 'neutral' : 'bad';

  const ledger: LedgerEntry[] = [
    {
      label: t('system.ledPipeline'),
      primary: fmtTimestamp(d.last_pipeline_run_at, readyLocale),
      secondary: d.last_pipeline_run_at ? fmtTimestampUtc(d.last_pipeline_run_at, readyLocale) : undefined,
      tone: pipelineTone,
      statusText: pipelineTone === 'good' ? t('system.pill.ok') : pipelineTone === 'bad' ? t('system.pill.alert') : '—',
      mono: true,
    },
    {
      label: t('system.ledPipelineStatus'),
      primary: d.last_pipeline_status ? localizeSystemStatus(d.last_pipeline_status, readyLocale, t) : '—',
      tone: pipelineTone,
      statusText: d.last_pipeline_status
        ? fmt.upper(localizeSystemStatus(d.last_pipeline_status, readyLocale, t))
        : t('system.pill.unknown'),
    },
    {
      label: t('system.ledTftPred'),
      primary: fmtTimestamp(d.last_tft_prediction_at, readyLocale),
      secondary: d.last_tft_prediction_at ? fmtTimestampUtc(d.last_tft_prediction_at, readyLocale) : undefined,
      tone: d.last_tft_prediction_at ? 'good' : 'neutral',
      statusText: d.last_tft_prediction_at ? t('system.pill.recorded') : t('system.pill.missing'),
      mono: true,
    },
    {
      label: t('system.ledTftBase'),
      primary: d.tft_reference_price_date ? fmtIsoDate(d.tft_reference_price_date) : '—',
      tone: 'neutral',
      statusText: d.tft_reference_price_date ? t('system.pill.reference') : '—',
      mono: true,
    },
    {
      label: t('system.ledTftTrained'),
      primary: fmtTimestamp(d.tft_model_trained_at, readyLocale),
      secondary: d.tft_model_trained_at ? fmtTimestampUtc(d.tft_model_trained_at, readyLocale) : undefined,
      tone: 'neutral',
      statusText: d.tft_model_trained_at ? t('system.pill.active') : '—',
      mono: true,
    },
    {
      label: t('system.ledPriceBar', { symbol: DEFAULT_COPPER_SYMBOL }),
      primary: d.price_bar_latest_date ? fmtIsoDate(d.price_bar_latest_date) : '—',
      tone: priceBarTone,
      statusText: priceBarTone === 'good' ? t('system.pill.fresh') : priceBarTone === 'bad' ? t('system.pill.stale') : '—',
      mono: true,
    },
    {
      label: t('system.ledStaleness'),
      primary:
        stalenessDays !== null
          ? t(fmt.plural(stalenessDays, { one: 'system.daysOne', other: 'system.daysOther' }) as 'system.daysOne' | 'system.daysOther', { n: fmt.int(stalenessDays) })
          : '—',
      tone: priceBarTone,
      statusText: stalenessDays === null ? t('system.pill.unknown') : stalenessDays <= 2 ? t('system.pill.slaOk') : stalenessDays <= 4 ? t('system.pill.warn') : t('system.pill.breach'),
    },
  ];

  return (
    <div className="cm-evidence-page space-y-6">
      {header}

      {/* Visual 4-stage pipeline freshness timeline & SLA bars */}
      <PipelineFreshnessTimeline data={d} />

      {/* Core Services & Snapshot Telemetry inside one hairline-split frame */}
      <div className="cm-ev-frame cm-ev-split-50">
        <section className="cm-ev-pane">
          <SectionHeader
            title={t('system.coreTitle')}
            description={t('system.coreDesc')}
          />
          <Row label={t('system.rowDb')} value={d.db_type ?? '—'} tone={d.db_type ? 'good' : 'neutral'} mono />
          <Row
            label={t('system.rowRedis')}
            value={d.redis_ok === null || d.redis_ok === undefined ? t('system.status.unknown') : d.redis_ok ? t('system.status.ok') : t('system.status.down')}
            tone={redisTone}
          />
          <Row
            label={t('system.rowLock')}
            value={d.pipeline_locked == null ? t('system.status.unknown') : d.pipeline_locked ? t('system.status.locked') : t('system.status.free')}
            tone={d.pipeline_locked === false ? 'good' : 'neutral'}
          />
          <Row
            label={t('system.rowModels')}
            value={isFiniteNum(d.models_found) ? fmtInt(d.models_found, readyLocale) : '—'}
            tone={modelTone}
          />
        </section>

        <section className="cm-ev-pane cm-ev-pane--subtle">
          <SectionHeader
            title={t('system.snapTitle')}
            description={t('system.snapDesc')}
          />
          <Row
            label={t('system.rowSnapAge')}
            value={fmtSeconds(snapshotAge, readyLocale)}
            tone={snapshotTone}
          />
          <Row label={t('system.rowNewsCount')} value={isFiniteNum(d.news_count) ? fmtInt(d.news_count, readyLocale) : '—'} />
          <Row label={t('system.rowPriceBars')} value={isFiniteNum(d.price_bars_count) ? fmtInt(d.price_bars_count, readyLocale) : '—'} />
          {d.last_snapshot_generated_at && (
            <Row
              label={t('system.rowLegacySnap')}
              value={fmtTimestamp(d.last_snapshot_generated_at, readyLocale)}
              mono
            />
          )}
          <Row
            label={t('system.rowServerTime')}
            value={fmtTimestamp(d.timestamp, readyLocale)}
            mono
          />
        </section>
      </div>

      {/* Timestamp Audit Ledger (border-b ledger rows, zero nested boxes) */}
      <section className="cm-ev-frame">
        <div className="cm-ev-pane border-b border-[var(--cm-border)]">
          <SectionHeader
            eyebrow={t('system.ledgerEyebrow')}
            title={t('system.ledgerTitle')}
            description={t('system.ledgerDesc')}
          />
        </div>
        <div role="list" aria-label={t('system.ledgerAria')}>
          {ledger.map((entry) => {
            const pillTone =
              entry.tone === 'good'
                ? 'cm-ev-pill--good'
                : entry.tone === 'bad'
                  ? 'cm-ev-pill--bad'
                  : '';
            return (
              <div key={entry.label} className="cm-ev-ledger-row" role="listitem">
                <span className="text-[var(--cm-muted)]">{entry.label}</span>
                <div className={`${entry.mono ? 'cm-mono ' : ''}cm-tabular text-[var(--cm-text)] flex flex-col`}>
                  <span>{entry.primary}</span>
                  {entry.secondary && (
                    <span className="cm-mono text-[11px] text-[var(--cm-muted)]">{entry.secondary}</span>
                  )}
                </div>
                <span className={`cm-ev-pill ${pillTone} justify-self-start md:justify-self-end`}>
                  <StatusDot tone={entry.tone} />
                  {entry.statusText}
                </span>
              </div>
            );
          })}
        </div>
      </section>

      {/* Architecture Boundary Frame */}
      <section className="cm-ev-frame">
        <div className="cm-ev-pane border-b border-[var(--cm-border)]">
          <SectionHeader
            eyebrow={t('system.storageEyebrow')}
            title={t('system.storageTitle')}
          />
        </div>
        <div className="cm-ev-split-50">
          <article className="cm-ev-boundary-cell">
            <h3>{t('system.hfTitle')}</h3>
            <p>
              {t('system.hfBodyPre')}<strong className="text-[var(--cm-text)] font-medium">{t('system.hfBodyStrong1')}</strong>{t('system.hfBodyMid')}<strong className="text-[var(--cm-text)] font-medium">{t('system.hfBodyStrong2')}</strong>{t('system.hfBodyPostShort')}
            </p>
          </article>
          <article className="cm-ev-boundary-cell">
            <h3>{t('system.apiTitle')}</h3>
            <p>{t('system.apiBody')}</p>
          </article>
        </div>
      </section>
    </div>
  );
}

function SystemPageWithRouter() {
  const [searchParams, setSearchParams] = useSearchParams();
  const view: 'status' | 'changelog' = searchParams.get('view') === 'changelog' ? 'changelog' : 'status';
  const handleViewChange = (next: 'status' | 'changelog') => {
    setSearchParams((prev) => {
      const updated = new URLSearchParams(prev);
      if (next === 'status') updated.delete('view');
      else updated.set('view', 'changelog');
      return updated;
    }, { replace: true });
  };
  return <SystemPageInner view={view} onViewChange={handleViewChange} />;
}

function SystemPageStandalone() {
  const [view, setView] = useState<'status' | 'changelog'>('status');
  return <SystemPageInner view={view} onViewChange={setView} />;
}

export const SystemPage = () => {
  const inRouter = useInRouterContext();
  return inRouter ? <SystemPageWithRouter /> : <SystemPageStandalone />;
};
