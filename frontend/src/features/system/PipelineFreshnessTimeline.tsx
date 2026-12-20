import { usePreferences } from '../../contexts/PreferencesContext';
import { ThresholdGauge, type GaugeStatus } from '../evidence/ThresholdGauge';
import {
  fmtInt,
  fmtIsoDate,
  fmtSeconds,
  fmtTimestamp,
  isFiniteNum,
} from '../evidence/evidence-format';
import type { HealthResponse } from '../../types';

export interface PipelineFreshnessTimelineProps {
  data: Partial<HealthResponse>;
}

export function PipelineFreshnessTimeline({ data }: PipelineFreshnessTimelineProps) {
  const { locale } = usePreferences();
  const tr = locale === 'tr';
  const stalenessDays = isFiniteNum(data.price_bar_staleness_days) ? data.price_bar_staleness_days : null;
  const priceStatus: GaugeStatus =
    stalenessDays === null ? 'N/A' : stalenessDays <= 2 ? 'PASS' : stalenessDays <= 4 ? 'WARN' : 'FAIL';

  const snapshotAgeSec = isFiniteNum(data.last_snapshot_age_seconds) ? data.last_snapshot_age_seconds : null;
  const snapshotAgeHours = snapshotAgeSec !== null ? snapshotAgeSec / 3600 : null;
  const snapshotStatus: GaugeStatus =
    snapshotAgeSec === null
      ? 'N/A'
      : snapshotAgeSec < 3600 * 24
        ? 'PASS'
        : snapshotAgeSec < 3600 * 36
          ? 'WARN'
          : 'FAIL';

  const modelsFound = isFiniteNum(data.models_found) ? fmtInt(data.models_found) : '—';
  const pipelineStatusLabel = data.last_pipeline_status ?? '—';
  const pipelinePillTone =
    data.last_pipeline_status === 'ok'
      ? 'cm-ev-pill--good'
      : data.last_pipeline_status === 'stale' || data.last_pipeline_status === 'failed'
        ? 'cm-ev-pill--bad'
        : data.last_pipeline_status === 'running'
          ? 'cm-ev-pill--forecast'
          : '';

  const lockLabel =
    data.pipeline_locked == null
      ? 'unknown'
      : data.pipeline_locked
        ? 'locked (running)'
        : 'unlocked';

  const priceBarDate = data.price_bar_latest_date ? fmtIsoDate(data.price_bar_latest_date) : null;
  const baselineDate = data.tft_reference_price_date ? fmtIsoDate(data.tft_reference_price_date) : null;
  const showAlignment = Boolean(priceBarDate && baselineDate && priceBarDate !== '—' && baselineDate !== '—');
  const isAligned = showAlignment && priceBarDate === baselineDate;

  return (
    <section className="cm-ev-frame" aria-label="Pipeline freshness timeline">
      <div className="cm-ev-band-head">
        <div>
          <p className="cm-eyebrow m-0">{tr ? 'HAT TELEMETRİSİ' : 'PIPELINE TELEMETRY'}</p>
          <h2 className="cm-display-serif cm-ev-card-heading mt-1">
            {tr ? 'Güncellik akışı ve SLA’lar' : 'Freshness flow & SLAs'}
          </h2>
        </div>
        <span className="text-xs text-[var(--cm-muted)]">
          {tr ? 'Piyasa kapanışı → Checkpoint → Worker → Snapshot' : 'Market close → Checkpoint → Worker → Snapshot'}
        </span>
      </div>

      <ol className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-4 m-0 p-0 list-none">
        {/* Stage 1: Market Close */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{tr ? '1 · Piyasa Kapanışı' : '1 · Market Close'}</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {priceBarDate ?? '—'}
          </strong>
          <span className="cm-ev-stage__sub cm-tabular">
            PriceBar lag: {stalenessDays !== null ? `${stalenessDays}d` : '—'}
          </span>
          <div className="mt-auto pt-1">
            <ThresholdGauge
              value={stalenessDays}
              domain={[0, 7]}
              max={2}
              tick={2}
              status={priceStatus}
              lowLabel="0d"
              highLabel="7d"
              ariaLabel={`Market close staleness SLA status ${priceStatus}, target at most 2 days`}
            />
          </div>
        </li>

        {/* Stage 2: Model Checkpoint */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{tr ? '2 · Model Checkpoint' : '2 · Model Checkpoint'}</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.tft_model_trained_at)}
          </strong>
          <span className="cm-ev-stage__sub">{tr ? 'Aktif TFT çıktısı' : 'TFT active artifact'}</span>
          <div className="mt-auto pt-1 flex flex-wrap gap-1.5">
            <span
              className={`cm-ev-pill cm-tabular ${
                isFiniteNum(data.models_found)
                  ? data.models_found > 0
                    ? 'cm-ev-pill--good'
                    : 'cm-ev-pill--bad'
                  : ''
              }`}
            >
              Models: {modelsFound}
            </span>
          </div>
        </li>

        {/* Stage 3: Worker Pipeline */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">3 · Worker Pipeline</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.last_pipeline_run_at)}
          </strong>
          <span className="cm-ev-stage__sub">arq scheduled task</span>
          <div className="mt-auto pt-1 flex flex-wrap gap-1.5">
            <span className={`cm-ev-pill ${pipelinePillTone}`}>
              Status: {pipelineStatusLabel}
            </span>
            <span className="cm-ev-pill">Lock: {lockLabel}</span>
          </div>
        </li>

        {/* Stage 4: Published Snapshot */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">4 · Published Snapshot</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.last_tft_prediction_at)}
          </strong>
          <span className="cm-ev-stage__sub cm-tabular">
            Baseline: <span className="cm-mono">{baselineDate ?? '—'}</span> · Age: {fmtSeconds(snapshotAgeSec)}
          </span>
          <div className="mt-auto pt-1">
            <ThresholdGauge
              value={snapshotAgeHours}
              domain={[0, 48]}
              max={24}
              tick={24}
              status={snapshotStatus}
              lowLabel="0h"
              highLabel="48h"
              ariaLabel={`Published snapshot age SLA status ${snapshotStatus}, target under 24 hours`}
            />
          </div>
        </li>
      </ol>

      {showAlignment && (
        <div
          className={`cm-ev-align-strip ${isAligned ? '' : 'cm-ev-align-strip--lag'}`}
          role="status"
        >
          <span className="text-[var(--cm-muted)]">
            Baseline close alignment
          </span>
          {isAligned ? (
            <span className="cm-ev-pill cm-ev-pill--good cm-tabular">
              Aligned · {baselineDate}
            </span>
          ) : (
            <span className="cm-ev-pill cm-ev-pill--warn cm-tabular">
              Lagging: baseline {baselineDate} vs latest market close {priceBarDate}
            </span>
          )}
        </div>
      )}
    </section>
  );
}
