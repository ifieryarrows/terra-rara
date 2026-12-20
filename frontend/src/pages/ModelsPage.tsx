import { useMemo, useState } from 'react';
import '../design/evidence.css';
import { MetricCard as Metric } from '../components/ui/MetricCard';
import { PageHeader } from '../components/ui/PageHeader';
import { ViewState } from '../components/ui/ViewState';
import { ModelsSkeleton } from '../components/skeletons';
import { RefreshButton } from '../components/ui/RefreshButton';
import { SectionHeader } from '../components/ui/SectionHeader';
import { usePreferences } from '../contexts/PreferencesContext';
import { localizeGateNote, localizeGaugeStatus } from '../i18n/domain';
import { useLongTermOutlook, useTftModelSummary } from '../hooks/useQueries';
import { DEFAULT_COPPER_SYMBOL } from '../config/instruments';
import {
  computeQualityGateThresholds,
  hasWeeklySignCollapse,
} from '../features/forecast/ModelReliability';
import { VerdictBanner } from '../features/evidence/VerdictBanner';
import { SignBalanceGauge, ThresholdGauge, type GaugeStatus } from '../features/evidence/ThresholdGauge';
import { FeatureImportanceChart } from '../features/evidence/FeatureImportanceChart';
import { StructuralCommitteeCard } from '../features/evidence/StructuralCommitteeCard';
import {
  fileBasename,
  fmtInt,
  fmtNum,
  fmtPct,
  fmtTimestamp,
  fmtTimestampUtc,
  isFiniteNum,
} from '../features/evidence/evidence-format';

function readConfigNumber(config: Record<string, unknown> | undefined, key: string): number | null {
  if (!config) return null;
  const val = config[key];
  return isFiniteNum(val) ? val : null;
}

function readNestedFoundationWeight(config: Record<string, unknown> | undefined): number | null {
  if (!config) return null;
  const fp = config.foundation_prior;
  if (fp && typeof fp === 'object' && 'weight' in fp) {
    const w = (fp as Record<string, unknown>).weight;
    return isFiniteNum(w) ? w : null;
  }
  return null;
}

export const ModelsPage = () => {
  const { readyLocale, t, fmt } = usePreferences();
  const { data, isLoading, isError, refetch, isFetching } = useTftModelSummary(DEFAULT_COPPER_SYMBOL);
  const longTerm = useLongTermOutlook(DEFAULT_COPPER_SYMBOL);
  const [configOpen, setConfigOpen] = useState(false);

  const configJson = useMemo(
    () => (configOpen && data?.config ? JSON.stringify(data.config, null, 2) : ''),
    [configOpen, data?.config],
  );

  const header = (
    <PageHeader
      eyebrow={t('models.eyebrow')}
      title={t('models.title')}
      description={
        <>
          {t('models.desc')}
          {data?.trained_at && (
            <span className="block">
              {t('models.trainedSub', { symbol: data.symbol, date: fmtTimestamp(data.trained_at, readyLocale) })}
            </span>
          )}
        </>
      }
      actions={
        <>
          {data?.quality_gate && (
            <span className={`cm-filter-chip cm-tone-${data.quality_gate.passed ? 'good' : 'bad'}`}>
              {t('models.gateLabel')}: {data.quality_gate.passed ? t('models.passed') : t('models.failed')}
            </span>
          )}
          <RefreshButton onClick={() => refetch()} busy={isFetching} />
        </>
      }
    />
  );

  if (isLoading) {
    return <ModelsSkeleton header={header} />;
  }

  if (isError || !data) {
    return (
      <div className="cm-evidence-page space-y-6">
        {header}
        <ViewState
          kind={isError ? 'error' : 'empty'}
          title={isError ? t('models.errorTitle') : t('models.emptyTitle')}
          description={t('models.errorDesc')}
          action={<RefreshButton onClick={() => refetch()} busy={isFetching} label={t('common.tryAgain')} />}
        />
      </div>
    );
  }

  const m = data.metrics ?? {};
  const gate = data.quality_gate;
  const thresholds = computeQualityGateThresholds(m.weekly_sample_count);
  const weeklyDa = m.weekly_directional_accuracy;
  const weeklyDaThreshold = thresholds.minWeeklyDa;
  const hasHacSharpe = isFiniteNum(m.weekly_sharpe_ratio_hac);
  const weeklySharpe = hasHacSharpe ? m.weekly_sharpe_ratio_hac : m.weekly_sharpe_ratio;
  const pi80Low = thresholds.pi80Low;
  const pi80High = thresholds.pi80High;
  const weeklyMaeRatio = m.weekly_mae_vs_naive_zero;
  const predPosRate = m.weekly_pred_positive_rate;
  const actualPosRate = m.weekly_actual_positive_rate;
  const signCollapsed = hasWeeklySignCollapse(predPosRate, actualPosRate);
  const sharpe = m.sharpe_ratio;
  const vr = m.variance_ratio;
  const mae = m.mae;
  const rmse = m.rmse;
  const sortino = m.sortino_ratio;
  const tail = m.tail_capture_rate;
  const tailCaptureThreshold = 0.35;

  const daStatus: GaugeStatus = !isFiniteNum(weeklyDa) ? 'N/A' : weeklyDa >= weeklyDaThreshold ? 'PASS' : 'FAIL';
  const sharpeStatus: GaugeStatus = !isFiniteNum(weeklySharpe)
    ? 'N/A'
    : weeklySharpe >= thresholds.minWeeklySharpe
      ? 'PASS'
      : 'FAIL';
  const pi80Status: GaugeStatus = !isFiniteNum(m.weekly_pi80_coverage)
    ? 'N/A'
    : m.weekly_pi80_coverage >= pi80Low && m.weekly_pi80_coverage <= pi80High
      ? 'PASS'
      : 'FAIL';
  const mrStatus: GaugeStatus = !isFiniteNum(m.weekly_magnitude_ratio)
    ? 'N/A'
    : m.weekly_magnitude_ratio >= thresholds.minWeeklyMagnitudeRatio &&
        m.weekly_magnitude_ratio <= thresholds.maxWeeklyMagnitudeRatio
      ? 'PASS'
      : 'FAIL';
  const maeStatus: GaugeStatus = !isFiniteNum(weeklyMaeRatio)
    ? 'N/A'
    : weeklyMaeRatio <= 1.0
      ? 'PASS'
      : weeklyMaeRatio <= thresholds.maxWeeklyMaeVsNaiveZero
        ? 'WARN'
        : 'FAIL';

  // Checkpoint spec sheet rows (strictly omit absent fields)
  const cfg = data.config;
  const specRows: Array<{ label: string; value: string; mono?: boolean }> = [];
  if (data.symbol) specRows.push({ label: t('models.spec.symbol'), value: data.symbol, mono: true });
  if (data.trained_at) specRows.push({ label: t('models.spec.trainedUtc'), value: fmtTimestampUtc(data.trained_at, readyLocale), mono: true });
  const ckptName = fileBasename(data.checkpoint_path);
  if (ckptName) specRows.push({ label: t('models.spec.checkpoint'), value: ckptName, mono: true });
  if (isFiniteNum(m.weekly_sample_count) && m.weekly_sample_count > 0) {
    specRows.push({
      label: t('models.spec.weeklyN'),
      value: `${fmtInt(m.weekly_sample_count, readyLocale)} / ${fmt.num(thresholds.nEff, 1, { useGrouping: false })}`,
    });
  }
  const hiddenSize = readConfigNumber(cfg, 'hidden_size');
  if (hiddenSize !== null) specRows.push({ label: t('models.spec.hiddenSize'), value: String(hiddenSize) });
  const encoderLen = readConfigNumber(cfg, 'max_encoder_length');
  if (encoderLen !== null) specRows.push({ label: t('models.spec.encoderLen'), value: `${encoderLen}${readyLocale === 'tr' ? 'g' : 'd'}` });
  const dropout = readConfigNumber(cfg, 'dropout');
  if (dropout !== null) specRows.push({ label: t('models.spec.dropout'), value: fmt.num(dropout, 2, { useGrouping: false }) });
  const mrmrK = readConfigNumber(cfg, 'mrmr_top_k');
  if (mrmrK !== null) specRows.push({ label: t('models.spec.mrmrK'), value: String(mrmrK) });
  const priorWeight = readNestedFoundationWeight(cfg);
  if (priorWeight !== null) {
    specRows.push({ label: t('models.spec.priorWeight'), value: fmt.num(priorWeight, 2, { useGrouping: false }) });
  }
  if (cfg && Array.isArray(cfg.ensemble_seeds) && cfg.ensemble_seeds.length > 0) {
    specRows.push({ label: t('models.spec.seeds'), value: String(cfg.ensemble_seeds.length) });
  }

  return (
    <div className="cm-evidence-page space-y-6">
      {header}

      {/* Anthropic-style Model Card + Checkpoint Spec Sheet inside single 1px hairline frame */}
      <section className="cm-ev-frame" aria-label={t('models.cardAria')}>
        <div className="cm-ev-split-75">
          <div className="cm-ev-pane flex flex-col gap-5 justify-between">
            <div className="space-y-2.5">
              <p className="cm-eyebrow m-0">{t('models.cardEyebrow')}</p>
              <h2 className="cm-display-serif cm-ev-card-heading">
                {t('models.cardHeading')}
              </h2>
              <p className="text-sm leading-relaxed text-[var(--cm-muted)] max-w-[66ch] m-0">
                {t('models.cardBody')}
              </p>
            </div>

            {gate ? (
              <VerdictBanner
                tone={gate.passed ? 'good' : 'bad'}
                badge={gate.passed ? t('models.gatePassedBadge') : t('models.gateFailedBadge')}
                title={gate.passed ? t('models.gatePassedTitle') : t('models.gateFailedTitle')}
                reasons={gate.reasons?.map((r) => localizeGateNote(r, readyLocale))}
                warnings={gate.warnings?.map((w) => localizeGateNote(w, readyLocale))}
              />
            ) : (
              <VerdictBanner
                tone="neutral"
                badge={t('models.telemetryBadge')}
                title={t('models.telemetryTitle')}
              />
            )}
          </div>

          <aside className="cm-ev-pane cm-ev-pane--subtle flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[var(--cm-border)]">
              <h2 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--cm-muted)] m-0">
                {t('models.specHeading')}
              </h2>
              <span className="cm-ev-pill cm-tabular">{readyLocale === 'tr' ? '5G' : '5D'} · √52</span>
            </div>
            {specRows.length > 0 ? (
              <dl className="cm-ev-spec-list">
                {specRows.map((row) => (
                  <div key={row.label} className="cm-ev-spec-row">
                    <dt>{row.label}</dt>
                    <dd className={row.mono ? 'cm-mono cm-tabular' : 'cm-tabular'}>{row.value}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="text-xs text-[var(--cm-muted)] m-0">
                {t('models.specEmpty')}
              </p>
            )}
          </aside>
        </div>
      </section>

      {/* Primary Horizon: Weekly Forecast (5D) */}
      <section>
        <SectionHeader
          eyebrow={t('models.primaryEyebrow')}
          title={t('models.primaryTitle')}
          description={t('models.primaryDesc')}
        />

        <div className="cm-ev-frame">
          {/* Row 1: Blocking Gate Matrix (shared 1px hairlines; preserves .cm-metric + .cm-metric-value.cm-tone-*) */}
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">{t('models.weeklyDa')}</p>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(weeklyDa) ? (weeklyDa >= weeklyDaThreshold ? 'good' : 'bad') : 'neutral'}`}>
              {fmtPct(weeklyDa, 2, readyLocale)}
            </p>
            <ThresholdGauge
              value={weeklyDa}
              domain={[0.3, 0.7]}
              min={weeklyDaThreshold}
              tick={weeklyDaThreshold}
              status={daStatus}
              lowLabel={fmt.pct(0.3, 0)}
              highLabel={fmt.pct(0.7, 0)}
              ariaLabel={t('models.weeklyDaAria', {
                status: localizeGaugeStatus(daStatus, readyLocale),
                min: fmt.int(Math.round(weeklyDaThreshold * 100)),
              })}
            />
            <p className="cm-metric-hint">
              {t('models.weeklyDaHint', { min: fmt.int(Math.round(weeklyDaThreshold * 100)) })}
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <div className="flex items-center justify-between gap-2">
              <p className="cm-metric-label">{t('models.weeklySharpe')}</p>
              <span className="cm-ev-pill cm-ev-pill--forecast">
                {hasHacSharpe ? t('models.hacBadge') : t('models.sampleBadge')}
              </span>
            </div>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(weeklySharpe) ? (weeklySharpe >= thresholds.minWeeklySharpe ? 'good' : 'bad') : 'neutral'}`}>
              {fmtNum(weeklySharpe, 2, readyLocale)}
            </p>
            <ThresholdGauge
              value={weeklySharpe}
              domain={[-1.5, 2.0]}
              min={thresholds.minWeeklySharpe}
              tick={thresholds.minWeeklySharpe}
              status={sharpeStatus}
              lowLabel={fmt.num(-1.5, 1)}
              highLabel={fmt.num(2.0, 1, { signed: true })}
              ariaLabel={t('models.weeklySharpeAria', { status: localizeGaugeStatus(sharpeStatus, readyLocale) })}
            />
            <p className="cm-metric-hint">
              {hasHacSharpe ? t('models.weeklySharpeHintHac') : t('models.weeklySharpeHintSample')}
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">{t('models.weeklyPi80')}</p>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(m.weekly_pi80_coverage) ? (m.weekly_pi80_coverage >= pi80Low && m.weekly_pi80_coverage <= pi80High ? 'good' : 'bad') : 'neutral'}`}>
              {fmtPct(m.weekly_pi80_coverage, 2, readyLocale)}
            </p>
            <ThresholdGauge
              value={m.weekly_pi80_coverage}
              domain={[0.4, 1.0]}
              min={pi80Low}
              max={pi80High}
              tick={0.8}
              status={pi80Status}
              lowLabel={fmt.pct(0.4, 0)}
              highLabel={fmt.pct(1.0, 0)}
              ariaLabel={t('models.weeklyPi80Aria', {
                status: localizeGaugeStatus(pi80Status, readyLocale),
                lo: fmt.int(Math.round(pi80Low * 100)),
                hi: fmt.int(Math.round(pi80High * 100)),
              })}
            />
            <p className="cm-metric-hint">
              {t('models.weeklyPi80Hint', {
                lo: fmt.int(Math.round(pi80Low * 100)),
                hi: fmt.int(Math.round(pi80High * 100)),
              })}
              {isFiniteNum(m.weekly_pi80_width_ratio) && t('models.weeklyPi80Width', { ratio: fmt.num(m.weekly_pi80_width_ratio, 2, { useGrouping: false }) })}
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">{t('models.weeklyMr')}</p>
            <p
              className={`cm-metric-value cm-tabular cm-tone-${
                isFiniteNum(m.weekly_magnitude_ratio)
                  ? m.weekly_magnitude_ratio >= 0.02 && m.weekly_magnitude_ratio <= 2.5
                    ? 'good'
                    : 'bad'
                  : 'neutral'
              }`}
            >
              {fmtNum(m.weekly_magnitude_ratio, 2, readyLocale)}
            </p>
            <ThresholdGauge
              value={m.weekly_magnitude_ratio}
              domain={[0, 3.0]}
              min={0.02}
              max={2.5}
              tick={1.0}
              status={mrStatus}
              lowLabel={fmt.num(0.0, 1)}
              highLabel={fmt.num(3.0, 1)}
              ariaLabel={t('models.weeklyMrAria', { status: localizeGaugeStatus(mrStatus, readyLocale) })}
            />
            <p className="cm-metric-hint">
              {t('models.weeklyMrHint')}
            </p>
          </div>

          {weeklyMaeRatio != null && (
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{t('models.weeklyMae')}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${weeklyMaeRatio <= 1.0 ? 'good' : weeklyMaeRatio <= thresholds.maxWeeklyMaeVsNaiveZero ? 'neutral' : 'bad'}`}>
                {fmtNum(weeklyMaeRatio, 3, readyLocale)}
              </p>
              <ThresholdGauge
                value={weeklyMaeRatio}
                domain={[0.8, 1.25]}
                max={thresholds.maxWeeklyMaeVsNaiveZero}
                tick={1.0}
                status={maeStatus}
                lowLabel={fmt.num(0.8, 2)}
                highLabel={fmt.num(1.25, 2)}
                ariaLabel={t('models.weeklyMaeAria', { status: localizeGaugeStatus(maeStatus, readyLocale) })}
              />
              <p className="cm-metric-hint">{t('models.weeklyMaeHint')}</p>
            </div>
          )}

          {(predPosRate != null || actualPosRate != null) && (
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{t('models.weeklySignBalance')}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${signCollapsed ? 'bad' : 'good'}`}>
                {predPosRate != null ? fmt.pct(predPosRate, 0) : '—'} /{' '}
                {actualPosRate != null ? fmt.pct(actualPosRate, 0) : '—'}
              </p>
              <SignBalanceGauge
                predPosRate={predPosRate}
                actualPosRate={actualPosRate}
                collapsed={signCollapsed}
              />
              <p className="cm-metric-hint">{t('models.weeklySignBalanceHint')}</p>
            </div>
          )}
          </div>

          {/* Row 2: Secondary 5D Stability Strip (hairline band inside same frame) */}
          <div className="cm-ev-band">
            <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
              <Metric
                label={t('models.weeklySortino')}
                value={fmtNum(m.weekly_sortino_ratio, 2, readyLocale)}
                tone={isFiniteNum(m.weekly_sortino_ratio) ? (m.weekly_sortino_ratio >= 0 ? 'good' : 'bad') : 'neutral'}
                hint={t('models.weeklySortinoHint')}
              />
              <Metric
                label={t('models.weeklyTail')}
                value={fmtPct(m.weekly_tail_capture_rate, 2, readyLocale)}
                tone={isFiniteNum(m.weekly_tail_capture_rate) ? (m.weekly_tail_capture_rate >= 0.30 ? 'good' : 'neutral') : 'neutral'}
                hint={t('models.weeklyTailHint')}
              />
              <Metric
                label={t('models.rawMr')}
                value={fmtNum(m.weekly_raw_magnitude_ratio, 2, readyLocale)}
                tone={
                  isFiniteNum(m.weekly_raw_magnitude_ratio)
                    ? m.weekly_raw_magnitude_ratio <= 1.8
                      ? 'good'
                      : m.weekly_raw_magnitude_ratio <= 3.0
                        ? 'neutral'
                        : 'bad'
                    : 'neutral'
                }
                hint={t('models.rawMrHint')}
              />
              <Metric
                label={t('models.capClip')}
                value={fmtPct(m.weekly_median_bound_applied_rate, 2, readyLocale)}
                tone={
                  isFiniteNum(m.weekly_median_bound_applied_rate)
                    ? m.weekly_median_bound_applied_rate <= 0.3
                      ? 'good'
                      : m.weekly_median_bound_applied_rate <= 0.5
                        ? 'neutral'
                        : 'bad'
                    : 'neutral'
                }
                hint={t('models.capClipHint')}
              />
              {isFiniteNum(m.weekly_pi96_coverage) && (
                <Metric
                  label={t('models.weeklyPi96')}
                  value={fmtPct(m.weekly_pi96_coverage, 2, readyLocale)}
                  tone={m.weekly_pi96_coverage >= thresholds.minPi96Cov ? 'good' : 'bad'}
                  hint={t('models.weeklyPi96Hint', { min: fmt.int(Math.round(thresholds.minPi96Cov * 100)) })}
                />
              )}
              {isFiniteNum(m.weekly_quantile_crossing_rate) && (
                <Metric
                  label={t('models.crossingRate')}
                  value={fmtPct(m.weekly_quantile_crossing_rate, 2, readyLocale)}
                  tone={m.weekly_quantile_crossing_rate <= thresholds.maxCrossingRate ? 'good' : 'bad'}
                  hint={t('models.crossingRateHint')}
                />
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Single-Step Diagnostics: Daily Path (T+1) — closed by default */}
      <details className="cm-data-disclosure cm-diagnostics">
        <summary>
          <span>{t('models.dailySummaryTitle')} <small>{t('models.dailySummaryMeta')}</small></span>
          <span aria-hidden="true">+</span>
        </summary>
        <p className="cm-section-description mb-3">
          {t('models.dailyDesc')}
        </p>
        <div className="cm-ev-frame">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-4">
            <Metric
              label={t('models.dailyDa')}
              value={fmtPct(m.directional_accuracy, 2, readyLocale)}
              tone={isFiniteNum(m.directional_accuracy) ? (m.directional_accuracy >= 0.50 ? 'good' : 'neutral') : 'neutral'}
              hint={t('models.dailyDaHint')}
            />
            <Metric
              label={t('models.dailySharpe')}
              value={fmtNum(sharpe, 3, readyLocale)}
              tone={isFiniteNum(sharpe) ? (sharpe >= -0.30 ? 'good' : 'neutral') : 'neutral'}
              hint={t('models.dailySharpeHint')}
            />
            <Metric
              label={t('models.dailySortino')}
              value={fmtNum(sortino, 3, readyLocale)}
              tone={isFiniteNum(sortino) ? (sortino >= 0 ? 'good' : 'bad') : 'neutral'}
              hint={t('models.dailySortinoHint')}
            />
            <Metric
              label={t('models.vr')}
              value={fmtNum(vr, 3, readyLocale)}
              tone={isFiniteNum(vr) ? (vr >= 0.25 && vr <= 2.5 ? 'good' : 'neutral') : 'neutral'}
              hint={t('models.vrHint')}
            />
            <Metric label="MAE" value={fmtNum(mae, 4, readyLocale)} hint={t('models.maeHint')} />
            <Metric label="RMSE" value={fmtNum(rmse, 4, readyLocale)} hint={t('models.rmseHint')} />
            <Metric
              label={t('models.dailyTail')}
              value={fmtPct(tail, 2, readyLocale)}
              tone={isFiniteNum(tail) ? (tail >= tailCaptureThreshold ? 'good' : 'neutral') : 'neutral'}
              hint={t('models.dailyTailHint')}
            />
            <Metric
              label={t('models.predActualStd')}
              value={`${fmtNum(m.pred_std, 4, readyLocale)} / ${fmtNum(m.actual_std, 4, readyLocale)}`}
              hint={t('models.predActualStdHint')}
            />
          </div>
        </div>
      </details>

      {/* Variable importance */}
      {data.variable_importance && data.variable_importance.length > 0 && (
        <FeatureImportanceChart
          items={data.variable_importance}
          method={data.variable_importance_method}
        />
      )}

      {/* Long-Term Structural Engine (fail-open) */}
      <StructuralCommitteeCard data={longTerm.data} />

      {/* Architecture & Known Boundaries */}
      <section aria-label={t('models.boundariesAria')}>
        <SectionHeader
          eyebrow={t('models.boundariesEyebrow')}
          title={t('models.boundariesTitle')}
          description={t('models.boundariesDesc')}
        />
        <div className="cm-ev-frame">
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            <article className="cm-ev-boundary-cell">
              <h3>{t('models.b1Title')}</h3>
              <p>{t('models.b1Body')}</p>
            </article>
            <article className="cm-ev-boundary-cell">
              <h3>{t('models.b2Title')}</h3>
              <p>{t('models.b2Body')}</p>
            </article>
            <article className="cm-ev-boundary-cell">
              <h3>{t('models.b3Title')}</h3>
              <p>{t('models.b3Body')}</p>
            </article>
          </div>
        </div>
      </section>

      {/* Lazy raw training config disclosure */}
      {data.config && Object.keys(data.config).length > 0 && (
        <details className="cm-data-disclosure" onToggle={(e) => setConfigOpen(e.currentTarget.open)}>
          <summary>{t('models.trainingConfig')}</summary>
          {configOpen && <pre>{configJson}</pre>}
        </details>
      )}
    </div>
  );
};
