import { useState } from 'react';
import { useInRouterContext, useSearchParams } from 'react-router-dom';
import '../design/evidence.css';
import { useSystemStatus } from '../hooks/useQueries';
import { usePreferences } from '../contexts/PreferencesContext';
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
  const { locale, t } = usePreferences();
  const tr = locale === 'tr';
  const { data, isLoading, isError, refetch, isFetching } = useSystemStatus();
  const header = (
    <div className="space-y-4">
      <PageHeader
        eyebrow={tr ? '04 / ERİŞİLEBİLİRLİK & GÜNCELLİK' : '04 / AVAILABILITY & FRESHNESS'}
        title={tr ? 'Sistem Durumu' : 'System Status'}
        description={tr ? 'Altyapı sağlığı, anlık görüntü güncelliği ve kuyruk bağlantısı.' : 'Infrastructure health, snapshot freshness and queue connectivity.'}
        actions={
          <>
            {view === 'status' && data?.status && (
              <span
                className={`cm-filter-chip cm-tone-${
                  data.status === 'healthy' ? 'good' : data.status === 'unhealthy' ? 'bad' : 'neutral'
                }`}
              >
                {data.status}
              </span>
            )}
            {view === 'status' && <RefreshButton onClick={() => refetch()} busy={isFetching} />}
          </>
        }
      />
      <div className="cm-entity-tabs cm-sys-tabs" role="tablist" aria-label="System view tabs">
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
          title={tr ? 'Sistem durumu kullanılamıyor' : 'System status is unavailable'}
          description={tr ? 'Sağlık servisine ulaşılamadı. Tekrar kontrol etmek için yenileyin.' : 'The health service could not be reached. Refresh to check availability again.'}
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
      label: tr ? 'Worker hattı tamamlandı' : 'Pipeline run (worker) completed',
      primary: fmtTimestamp(d.last_pipeline_run_at),
      secondary: d.last_pipeline_run_at ? fmtTimestampUtc(d.last_pipeline_run_at) : undefined,
      tone: pipelineTone,
      statusText: pipelineTone === 'good' ? 'OK' : pipelineTone === 'bad' ? 'ALERT' : '—',
      mono: true,
    },
    {
      label: tr ? 'Hat durumu' : 'Pipeline status',
      primary: d.last_pipeline_status ?? '—',
      tone: pipelineTone,
      statusText: d.last_pipeline_status ? d.last_pipeline_status.toUpperCase() : 'UNKNOWN',
    },
    {
      label: tr ? 'TFT tahmini kaydedildi' : 'TFT prediction persisted',
      primary: fmtTimestamp(d.last_tft_prediction_at),
      secondary: d.last_tft_prediction_at ? fmtTimestampUtc(d.last_tft_prediction_at) : undefined,
      tone: d.last_tft_prediction_at ? 'good' : 'neutral',
      statusText: d.last_tft_prediction_at ? 'RECORDED' : 'MISSING',
      mono: true,
    },
    {
      label: tr ? 'TFT referans kapanış tarihi' : 'TFT baseline close date',
      primary: d.tft_reference_price_date ? fmtIsoDate(d.tft_reference_price_date) : '—',
      tone: 'neutral',
      statusText: d.tft_reference_price_date ? 'REFERENCE' : '—',
      mono: true,
    },
    {
      label: tr ? 'TFT modeli eğitildi' : 'TFT model trained',
      primary: fmtTimestamp(d.tft_model_trained_at),
      secondary: d.tft_model_trained_at ? fmtTimestampUtc(d.tft_model_trained_at) : undefined,
      tone: 'neutral',
      statusText: d.tft_model_trained_at ? 'ACTIVE' : '—',
      mono: true,
    },
    {
      label: tr ? `Son PriceBar (${DEFAULT_COPPER_SYMBOL})` : `Latest PriceBar (${DEFAULT_COPPER_SYMBOL})`,
      primary: d.price_bar_latest_date ? fmtIsoDate(d.price_bar_latest_date) : '—',
      tone: priceBarTone,
      statusText: priceBarTone === 'good' ? 'FRESH' : priceBarTone === 'bad' ? 'STALE' : '—',
      mono: true,
    },
    {
      label: 'PriceBar staleness',
      primary:
        stalenessDays !== null
          ? `${stalenessDays} day${stalenessDays === 1 ? '' : 's'}`
          : '—',
      tone: priceBarTone,
      statusText: stalenessDays === null ? 'UNKNOWN' : stalenessDays <= 2 ? 'SLA OK' : stalenessDays <= 4 ? 'WARN' : 'BREACH',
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
            title="Core services"
            description="Availability reported by the health service."
          />
          <Row label="Database" value={d.db_type ?? '—'} tone={d.db_type ? 'good' : 'neutral'} mono />
          <Row
            label="Redis queue"
            value={d.redis_ok === null || d.redis_ok === undefined ? 'unknown' : d.redis_ok ? 'ok' : 'down'}
            tone={redisTone}
          />
          <Row
            label="Pipeline lock"
            value={d.pipeline_locked == null ? 'unknown' : d.pipeline_locked ? 'locked (running)' : 'free'}
            tone={d.pipeline_locked === false ? 'good' : 'neutral'}
          />
          <Row
            label="Trained models on disk"
            value={isFiniteNum(d.models_found) ? fmtInt(d.models_found) : '—'}
            tone={modelTone}
          />
        </section>

        <section className="cm-ev-pane cm-ev-pane--subtle">
          <SectionHeader
            title="Snapshot & data"
            description="Stored observations and the latest available snapshot."
          />
          <Row
            label="Latest snapshot age"
            value={fmtSeconds(snapshotAge)}
            tone={snapshotTone}
          />
          <Row label="News articles" value={isFiniteNum(d.news_count) ? fmtInt(d.news_count) : '—'} />
          <Row label="Price bars" value={isFiniteNum(d.price_bars_count) ? fmtInt(d.price_bars_count) : '—'} />
          {d.last_snapshot_generated_at && (
            <Row
              label="Legacy snapshot generated"
              value={fmtTimestamp(d.last_snapshot_generated_at)}
              mono
            />
          )}
          <Row
            label="Server timestamp"
            value={fmtTimestamp(d.timestamp)}
            mono
          />
        </section>
      </div>

      {/* Timestamp Audit Ledger (border-b ledger rows, zero nested boxes) */}
      <section className="cm-ev-frame">
        <div className="cm-ev-pane border-b border-[var(--cm-border)]">
          <SectionHeader
            eyebrow="TIMESTAMP AUDIT LEDGER"
            title="Data freshness"
            description="Compare the worker run, forecast creation and underlying market date separately. A recent run can still use an older market close."
          />
        </div>
        <div role="list" aria-label="Timestamp audit ledger">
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
            eyebrow="STORAGE & SERVING BOUNDARIES"
            title="Model artifact storage"
          />
        </div>
        <div className="cm-ev-split-50">
          <article className="cm-ev-boundary-cell">
            <h3>HF Hub Artifact Store</h3>
            <p>
              HF Hub is used <strong className="text-[var(--cm-text)] font-medium">only as a model artifact store</strong> — the weekly training workflow uploads the TFT checkpoint there, and the worker downloads it back on cold start. The daily pipeline does <strong className="text-[var(--cm-text)] font-medium">not</strong> write predictions or logs to HF.
            </p>
          </article>
          <article className="cm-ev-boundary-cell">
            <h3>Snapshot-Only API Boundary</h3>
            <p>
              HTTP serving endpoints read persisted snapshots and health metadata exclusively from this database — zero inline model training or inference executes inside request handlers.
            </p>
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
