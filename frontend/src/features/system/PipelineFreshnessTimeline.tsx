import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeGaugeStatus, localizeSystemStatus } from '../../i18n/domain';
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
  const { readyLocale, t, fmt } = usePreferences();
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

  const modelsFound = isFiniteNum(data.models_found) ? fmtInt(data.models_found, readyLocale) : '—';
  const pipelineStatusLabel = data.last_pipeline_status ? localizeSystemStatus(data.last_pipeline_status, readyLocale, t) : '—';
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
      ? t('system.status.unknown')
      : data.pipeline_locked
        ? t('system.status.locked')
        : t('system.status.unlocked');

  const dayUnit = readyLocale === 'tr' ? 'g' : 'd';
  const hourUnit = readyLocale === 'tr' ? 'sa' : 'h';

  const priceBarDate = data.price_bar_latest_date ? fmtIsoDate(data.price_bar_latest_date) : null;
  const baselineDate = data.tft_reference_price_date ? fmtIsoDate(data.tft_reference_price_date) : null;
  const showAlignment = Boolean(priceBarDate && baselineDate && priceBarDate !== '—' && baselineDate !== '—');
  const isAligned = showAlignment && priceBarDate === baselineDate;

  return (
    <section className="cm-ev-frame" aria-label={t('freshness.aria')}>
      <div className="cm-ev-band-head">
        <div>
          <p className="cm-eyebrow m-0">{t('freshness.eyebrow')}</p>
          <h2 className="cm-display-serif cm-ev-card-heading mt-1">
            {t('freshness.title')}
          </h2>
        </div>
        <span className="text-xs text-[var(--cm-muted)]">
          {t('freshness.flow')}
        </span>
      </div>

      <ol className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-4 m-0 p-0 list-none">
        {/* Stage 1: Market Close */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{t('freshness.s1')}</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {priceBarDate ?? '—'}
          </strong>
          <span className="cm-ev-stage__sub cm-tabular">
            {t('freshness.s1Lag', { lag: stalenessDays !== null ? `${fmt.int(stalenessDays)}${dayUnit}` : '—' })}
          </span>
          <div className="mt-auto pt-1">
            <ThresholdGauge
              value={stalenessDays}
              domain={[0, 7]}
              max={2}
              tick={2}
              status={priceStatus}
              lowLabel={`0${dayUnit}`}
              highLabel={`7${dayUnit}`}
              ariaLabel={t('freshness.s1Aria', { status: localizeGaugeStatus(priceStatus, readyLocale) })}
            />
          </div>
        </li>

        {/* Stage 2: Model Checkpoint */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{t('freshness.s2')}</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.tft_model_trained_at, readyLocale)}
          </strong>
          <span className="cm-ev-stage__sub">{t('freshness.s2Sub')}</span>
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
              {t('freshness.s2Models', { count: modelsFound })}
            </span>
          </div>
        </li>

        {/* Stage 3: Worker Pipeline */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{t('freshness.s3')}</span>
            <span className="cm-ev-stage__arrow" aria-hidden="true">→</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.last_pipeline_run_at, readyLocale)}
          </strong>
          <span className="cm-ev-stage__sub">{t('freshness.s3Sub')}</span>
          <div className="mt-auto pt-1 flex flex-wrap gap-1.5">
            <span className={`cm-ev-pill ${pipelinePillTone}`}>
              {t('freshness.s3Status', { status: pipelineStatusLabel })}
            </span>
            <span className="cm-ev-pill">{t('freshness.s3Lock', { lock: lockLabel })}</span>
          </div>
        </li>

        {/* Stage 4: Published Snapshot */}
        <li className="cm-ev-stage">
          <div className="cm-ev-stage__head">
            <span className="cm-ev-stage__label">{t('freshness.s4')}</span>
          </div>
          <strong className="cm-ev-stage__primary cm-mono cm-tabular">
            {fmtTimestamp(data.last_tft_prediction_at, readyLocale)}
          </strong>
          <span className="cm-ev-stage__sub cm-tabular">
            {t('freshness.s4Base')} <span className="cm-mono">{baselineDate ?? '—'}</span> · {t('freshness.s4Age', { age: fmtSeconds(snapshotAgeSec, readyLocale) })}
          </span>
          <div className="mt-auto pt-1">
            <ThresholdGauge
              value={snapshotAgeHours}
              domain={[0, 48]}
              max={24}
              tick={24}
              status={snapshotStatus}
              lowLabel={`0${hourUnit}`}
              highLabel={`48${hourUnit}`}
              ariaLabel={t('freshness.s4Aria', { status: localizeGaugeStatus(snapshotStatus, readyLocale) })}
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
            {t('freshness.alignTitle')}
          </span>
          {isAligned ? (
            <span className="cm-ev-pill cm-ev-pill--good cm-tabular">
              {t('freshness.aligned', { date: baselineDate! })}
            </span>
          ) : (
            <span className="cm-ev-pill cm-ev-pill--warn cm-tabular">
              {t('freshness.lagging', { base: baselineDate!, latest: priceBarDate! })}
            </span>
          )}
        </div>
      )}
    </section>
  );
}
