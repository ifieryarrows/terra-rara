import { useMemo, useState } from 'react';
import '../design/evidence.css';
import { MetricCard as Metric } from '../components/ui/MetricCard';
import { PageHeader } from '../components/ui/PageHeader';
import { ViewState } from '../components/ui/ViewState';
import { ModelsSkeleton } from '../components/skeletons';
import { RefreshButton } from '../components/ui/RefreshButton';
import { SectionHeader } from '../components/ui/SectionHeader';
import { usePreferences } from '../contexts/PreferencesContext';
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
  const { locale, t } = usePreferences();
  const tr = locale === 'tr';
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
              {data.symbol} · Checkpoint trained {fmtTimestamp(data.trained_at)}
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
          title={isError ? 'Model intelligence could not be loaded' : 'No model metadata available'}
          description="Checkpoint details and validation metrics will appear when they are available. You can check again or inspect the System page for availability."
          action={<RefreshButton onClick={() => refetch()} busy={isFetching} label="Try again" />}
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
  if (data.symbol) specRows.push({ label: 'Symbol', value: data.symbol, mono: true });
  if (data.trained_at) specRows.push({ label: 'Trained (UTC)', value: fmtTimestampUtc(data.trained_at), mono: true });
  const ckptName = fileBasename(data.checkpoint_path);
  if (ckptName) specRows.push({ label: 'Checkpoint', value: ckptName, mono: true });
  if (isFiniteNum(m.weekly_sample_count) && m.weekly_sample_count > 0) {
    specRows.push({
      label: 'Weekly N / n_eff',
      value: `${fmtInt(m.weekly_sample_count)} / ${thresholds.nEff.toFixed(1)}`,
    });
  }
  const hiddenSize = readConfigNumber(cfg, 'hidden_size');
  if (hiddenSize !== null) specRows.push({ label: 'Hidden size', value: String(hiddenSize) });
  const encoderLen = readConfigNumber(cfg, 'max_encoder_length');
  if (encoderLen !== null) specRows.push({ label: 'Encoder length', value: `${encoderLen}d` });
  const dropout = readConfigNumber(cfg, 'dropout');
  if (dropout !== null) specRows.push({ label: 'Dropout', value: dropout.toFixed(2) });
  const mrmrK = readConfigNumber(cfg, 'mrmr_top_k');
  if (mrmrK !== null) specRows.push({ label: 'MRMR top-k', value: String(mrmrK) });
  const priorWeight = readNestedFoundationWeight(cfg);
  if (priorWeight !== null) {
    specRows.push({ label: 'Chronos-2 prior weight', value: priorWeight.toFixed(2) });
  }
  if (cfg && Array.isArray(cfg.ensemble_seeds) && cfg.ensemble_seeds.length > 0) {
    specRows.push({ label: 'Ensemble seeds', value: String(cfg.ensemble_seeds.length) });
  }

  return (
    <div className="cm-evidence-page space-y-6">
      {header}

      {/* Anthropic-style Model Card + Checkpoint Spec Sheet inside single 1px hairline frame */}
      <section className="cm-ev-frame" aria-label="Model card overview">
        <div className="cm-ev-split-75">
          <div className="cm-ev-pane flex flex-col gap-5 justify-between">
            <div className="space-y-2.5">
              <p className="cm-eyebrow m-0">{tr ? 'MODEL KARTI' : 'MODEL CARD'}</p>
              <h2 className="cm-display-serif cm-ev-card-heading">
                {tr ? '5G TFT-ASRO topluluğu ve nedensel kalibrasyon yığını' : '5D TFT-ASRO ensemble & causal calibration stack'}
              </h2>
              <p className="text-sm leading-relaxed text-[var(--cm-muted)] max-w-[66ch] m-0">
                {tr
                  ? 'Birincil beş günlük birikimli log-getiri tahminleri; durağan Core-5 TFT-ASRO topluluğu, fail-open Chronos-2 temel önseli, oynaklık-normalize çift yönlü asimetrik Split CQR aralıkları ve Tactical 5D v8 katmanını birleştirir. Canlı haber ve FinBERT sinyalleri model sonrası yorum ve risk katmanına ayrılmıştır.'
                  : 'Primary five-day cumulative log-return forecasts combine a compact stationary Core-5 TFT-ASRO ensemble with a fail-open Chronos-2 foundation prior, volatility-normalized Two-Sided Asymmetric Split CQR intervals, and the Tactical 5D v8 excursion layer. Live news and FinBERT signals are decoupled to the post-model commentary and risk layer.'}
              </p>
            </div>

            {gate ? (
              <VerdictBanner
                tone={gate.passed ? 'good' : 'bad'}
                badge={gate.passed ? (tr ? 'Kapı Geçti' : 'Gate Passed') : (tr ? 'Kapı Başarısız' : 'Gate Failed')}
                title={gate.passed
                  ? (tr ? 'Aktif checkpoint birincil 5G yükseltme ölçütlerini karşılıyor' : 'Active checkpoint meets primary 5D promotion criteria')
                  : (tr ? 'Checkpoint bir veya daha fazla yükseltme kontrolünde uyarı verdi' : 'Checkpoint flagged one or more promotion checks')}
                reasons={gate.reasons}
                warnings={gate.warnings}
              />
            ) : (
              <VerdictBanner
                tone="neutral"
                badge={tr ? 'Telemetri' : 'Telemetry'}
                title={tr ? 'Ekli kapı kararı olmadan yayınlanan doğrulama metrikleri gösteriliyor.' : 'Showing published validation metrics without an attached gate verdict payload.'}
              />
            )}
          </div>

          <aside className="cm-ev-pane cm-ev-pane--subtle flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[var(--cm-border)]">
              <h2 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--cm-muted)] m-0">
                {tr ? 'Checkpoint Teknik Özeti' : 'Checkpoint Spec Sheet'}
              </h2>
              <span className="cm-ev-pill cm-tabular">5D · √52</span>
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
                No checkpoint configuration metadata was attached to this summary payload.
              </p>
            )}
          </aside>
        </div>
      </section>

      {/* Primary Horizon: Weekly Forecast (5D) */}
      <section>
        <SectionHeader
          eyebrow={tr ? 'BİRİNCİL / 5 İŞ GÜNÜ' : 'PRIMARY / 5 TRADING DAYS'}
          title={tr ? 'Haftalık strateji' : 'Weekly strategy'}
          description={tr
            ? 'Önce beş günlük birikimli tahmini okuyun. Haftalık risk oranları √52 yıllıklandırma ve mevcutsa Newey-West HAC varyans düzeltmesi kullanır.'
            : 'Read the five-day cumulative forecast first. Weekly risk ratios use √52 annualization and Newey-West HAC variance adjustment when available.'}
        />

        <div className="cm-ev-frame">
          {/* Row 1: Blocking Gate Matrix (shared 1px hairlines; preserves .cm-metric + .cm-metric-value.cm-tone-*) */}
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">{tr ? 'Haftalık Yön Doğruluğu' : 'Weekly Directional Accuracy'}</p>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(weeklyDa) ? (weeklyDa >= weeklyDaThreshold ? 'good' : 'bad') : 'neutral'}`}>
              {fmtPct(weeklyDa)}
            </p>
            <ThresholdGauge
              value={weeklyDa}
              domain={[0.3, 0.7]}
              min={weeklyDaThreshold}
              tick={weeklyDaThreshold}
              status={daStatus}
              lowLabel="30%"
              highLabel="70%"
              ariaLabel={`Weekly directional accuracy gate status ${daStatus}, minimum ${(weeklyDaThreshold * 100).toFixed(0)} percent`}
            />
            <p className="cm-metric-hint">
              Weekly sign accuracy · gate ≥ {(weeklyDaThreshold * 100).toFixed(0)}%
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <div className="flex items-center justify-between gap-2">
              <p className="cm-metric-label">Weekly Sharpe Ratio</p>
              <span className="cm-ev-pill cm-ev-pill--forecast">
                {hasHacSharpe ? 'HAC √52' : 'Sample √52'}
              </span>
            </div>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(weeklySharpe) ? (weeklySharpe >= thresholds.minWeeklySharpe ? 'good' : 'bad') : 'neutral'}`}>
              {fmtNum(weeklySharpe, 2)}
            </p>
            <ThresholdGauge
              value={weeklySharpe}
              domain={[-1.5, 2.0]}
              min={thresholds.minWeeklySharpe}
              tick={thresholds.minWeeklySharpe}
              status={sharpeStatus}
              lowLabel="-1.5"
              highLabel="+2.0"
              ariaLabel={`Weekly Sharpe ratio gate status ${sharpeStatus}, minimum -0.35`}
            />
            <p className="cm-metric-hint">
              {hasHacSharpe ? 'Newey-West HAC √52 · gate ≥ -0.35' : 'Sample √52 · gate ≥ -0.35'}
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">Weekly PI80 Coverage</p>
            <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(m.weekly_pi80_coverage) ? (m.weekly_pi80_coverage >= pi80Low && m.weekly_pi80_coverage <= pi80High ? 'good' : 'bad') : 'neutral'}`}>
              {fmtPct(m.weekly_pi80_coverage)}
            </p>
            <ThresholdGauge
              value={m.weekly_pi80_coverage}
              domain={[0.4, 1.0]}
              min={pi80Low}
              max={pi80High}
              tick={0.8}
              status={pi80Status}
              lowLabel="40%"
              highLabel="100%"
              ariaLabel={`Weekly PI80 coverage gate status ${pi80Status}, target band ${(pi80Low * 100).toFixed(0)} to ${(pi80High * 100).toFixed(0)} percent`}
            />
            <p className="cm-metric-hint">
              80% interval empirical coverage · gate [{(pi80Low * 100).toFixed(0)}%, {(pi80High * 100).toFixed(0)}%]
              {isFiniteNum(m.weekly_pi80_width_ratio) && ` · width ${m.weekly_pi80_width_ratio.toFixed(2)}×`}
            </p>
          </div>

          <div className="cm-metric" data-cm-route-reveal="surface">
            <p className="cm-metric-label">Weekly Magnitude Ratio</p>
            <p
              className={`cm-metric-value cm-tabular cm-tone-${
                isFiniteNum(m.weekly_magnitude_ratio)
                  ? m.weekly_magnitude_ratio >= 0.02 && m.weekly_magnitude_ratio <= 2.5
                    ? 'good'
                    : 'bad'
                  : 'neutral'
              }`}
            >
              {fmtNum(m.weekly_magnitude_ratio, 2)}
            </p>
            <ThresholdGauge
              value={m.weekly_magnitude_ratio}
              domain={[0, 3.0]}
              min={0.02}
              max={2.5}
              tick={1.0}
              status={mrStatus}
              lowLabel="0.0"
              highLabel="3.0"
              ariaLabel={`Weekly magnitude ratio gate status ${mrStatus}, band 0.02 to 2.50`}
            />
            <p className="cm-metric-hint">
              Bounded pred |abs| / actual |abs| · gate [0.02, 2.50]
            </p>
          </div>

          {weeklyMaeRatio != null && (
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">Weekly MAE vs Naive</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${weeklyMaeRatio <= 1.0 ? 'good' : weeklyMaeRatio <= thresholds.maxWeeklyMaeVsNaiveZero ? 'neutral' : 'bad'}`}>
                {fmtNum(weeklyMaeRatio, 3)}
              </p>
              <ThresholdGauge
                value={weeklyMaeRatio}
                domain={[0.8, 1.25]}
                max={thresholds.maxWeeklyMaeVsNaiveZero}
                tick={1.0}
                status={maeStatus}
                lowLabel="0.80"
                highLabel="1.25"
                ariaLabel={`Weekly MAE vs naive zero status ${maeStatus}, ceiling 1.12`}
              />
              <p className="cm-metric-hint">Zero-baseline error ratio · gate ≤ 1.12</p>
            </div>
          )}

          {(predPosRate != null || actualPosRate != null) && (
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">Weekly Sign Balance</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${signCollapsed ? 'bad' : 'good'}`}>
                {predPosRate != null ? `${(predPosRate * 100).toFixed(0)}%` : '—'} /{' '}
                {actualPosRate != null ? `${(actualPosRate * 100).toFixed(0)}%` : '—'}
              </p>
              <SignBalanceGauge
                predPosRate={predPosRate}
                actualPosRate={actualPosRate}
                collapsed={signCollapsed}
              />
              <p className="cm-metric-hint">Predicted vs actual positive weeks · anti-collapse</p>
            </div>
          )}
          </div>

          {/* Row 2: Secondary 5D Stability Strip (hairline band inside same frame) */}
          <div className="cm-ev-band">
            <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
              <Metric
                label="Weekly Sortino Ratio"
                value={fmtNum(m.weekly_sortino_ratio, 2)}
                tone={isFiniteNum(m.weekly_sortino_ratio) ? (m.weekly_sortino_ratio >= 0 ? 'good' : 'bad') : 'neutral'}
                hint="Penalizes downside volatility only (√52 factor)"
              />
              <Metric
                label="Weekly Tail Capture"
                value={fmtPct(m.weekly_tail_capture_rate)}
                tone={isFiniteNum(m.weekly_tail_capture_rate) ? (m.weekly_tail_capture_rate >= 0.30 ? 'good' : 'neutral') : 'neutral'}
                hint="Correct direction on extreme weekly moves · diagnostic ≥ 30%"
              />
              <Metric
                label="Raw Magnitude Ratio"
                value={fmtNum(m.weekly_raw_magnitude_ratio, 2)}
                tone={
                  isFiniteNum(m.weekly_raw_magnitude_ratio)
                    ? m.weekly_raw_magnitude_ratio <= 1.8
                      ? 'good'
                      : m.weekly_raw_magnitude_ratio <= 3.0
                        ? 'neutral'
                        : 'bad'
                    : 'neutral'
                }
                hint="Pre-cap neural network scale · warns if > 1.8"
              />
              <Metric
                label="Cap Clipping Rate"
                value={fmtPct(m.weekly_median_bound_applied_rate)}
                tone={
                  isFiniteNum(m.weekly_median_bound_applied_rate)
                    ? m.weekly_median_bound_applied_rate <= 0.3
                      ? 'good'
                      : m.weekly_median_bound_applied_rate <= 0.5
                        ? 'neutral'
                        : 'bad'
                    : 'neutral'
                }
                hint="Fraction of predictions capped by weekly median ceiling"
              />
              {isFiniteNum(m.weekly_pi96_coverage) && (
                <Metric
                  label="Weekly PI96 Coverage"
                  value={fmtPct(m.weekly_pi96_coverage)}
                  tone={m.weekly_pi96_coverage >= thresholds.minPi96Cov ? 'good' : 'bad'}
                  hint={`96% tail interval coverage · min ${(thresholds.minPi96Cov * 100).toFixed(0)}%`}
                />
              )}
              {isFiniteNum(m.weekly_quantile_crossing_rate) && (
                <Metric
                  label="Quantile Crossing Rate"
                  value={fmtPct(m.weekly_quantile_crossing_rate)}
                  tone={m.weekly_quantile_crossing_rate <= thresholds.maxCrossingRate ? 'good' : 'bad'}
                  hint="Structural monotonicity · gate 0.00%"
                />
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Single-Step Diagnostics: Daily Path (T+1) — closed by default */}
      <details className="cm-data-disclosure cm-diagnostics">
        <summary>
          <span>Daily diagnostics <small>T+1 · single-step evidence</small></span>
          <span aria-hidden="true">+</span>
        </summary>
        <p className="cm-section-description mb-3">
          These metrics describe the daily path. Daily risk ratios use √252 annualization and are non-blocking diagnostics; evaluate them separately from the weekly strategy above.
        </p>
        <div className="cm-ev-frame">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-4">
            <Metric
              label="Daily Directional Accuracy"
              value={fmtPct(m.directional_accuracy)}
              tone={isFiniteNum(m.directional_accuracy) ? (m.directional_accuracy >= 0.50 ? 'good' : 'neutral') : 'neutral'}
              hint="Single-day (T+1) direction accuracy · non-blocking"
            />
            <Metric
              label="Daily Sharpe Ratio"
              value={fmtNum(sharpe, 3)}
              tone={isFiniteNum(sharpe) ? (sharpe >= -0.30 ? 'good' : 'neutral') : 'neutral'}
              hint="252-day annualized sanity check · diagnostic ≥ -0.30"
            />
            <Metric
              label="Daily Sortino Ratio"
              value={fmtNum(sortino, 3)}
              tone={isFiniteNum(sortino) ? (sortino >= 0 ? 'good' : 'bad') : 'neutral'}
              hint="Single-day downside risk-adjusted return · √252"
            />
            <Metric
              label="Variance Ratio"
              value={fmtNum(vr, 3)}
              tone={isFiniteNum(vr) ? (vr >= 0.25 && vr <= 2.5 ? 'good' : 'neutral') : 'neutral'}
              hint="pred σ / actual σ · diagnostic [0.25, 2.50]"
            />
            <Metric label="MAE" value={fmtNum(mae)} hint="Average absolute daily prediction error; lower is better" />
            <Metric label="RMSE" value={fmtNum(rmse)} hint="Daily error measure that weighs larger misses more heavily" />
            <Metric
              label="Daily Tail Capture"
              value={fmtPct(tail)}
              tone={isFiniteNum(tail) ? (tail >= tailCaptureThreshold ? 'good' : 'neutral') : 'neutral'}
              hint="Correct direction on extreme daily moves · diagnostic ≥ 35%"
            />
            <Metric
              label="Pred σ / Actual σ"
              value={`${fmtNum(m.pred_std, 4)} / ${fmtNum(m.actual_std, 4)}`}
              hint="Daily standard deviation ratio"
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
      <section aria-label="Architecture and known boundaries">
        <SectionHeader
          eyebrow="METHODOLOGY BOUNDARIES"
          title="Architecture & known boundaries"
          description="Explicit separation of horizons, inputs and fallbacks prevents diagnostic confusion."
        />
        <div className="cm-ev-frame">
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            <article className="cm-ev-boundary-cell">
              <h3>Horizon Isolation</h3>
              <p>
                Primary 5D forecasts annualize with √52 and HAC adjustment. Single-step T+1 diagnostics use √252. Structural 20D/60D/120D outlooks use √12/√4/√2 purged walk-forward splits and are never pooled into one score.
              </p>
            </article>
            <article className="cm-ev-boundary-cell">
              <h3>Post-Model News Decoupling</h3>
              <p>
                FinBERT and headline sentiment do not feed live TFT-ASRO training by default. Qualitative narratives remain in the post-model commentary and catalyst risk layer to avoid unstationary regime leakage.
              </p>
            </article>
            <article className="cm-ev-boundary-cell">
              <h3>Fail-Open Calibration</h3>
              <p>
                Chronos-2 foundation prior, Volatility-Regime Ridge, and HAR-YZ-Rough stress scaling step down gracefully when validation guards fail, preserving strictly non-crossing quantiles across inference paths.
              </p>
            </article>
          </div>
        </div>
      </section>

      {/* Lazy raw training config disclosure */}
      {data.config && Object.keys(data.config).length > 0 && (
        <details className="cm-data-disclosure" onToggle={(e) => setConfigOpen(e.currentTarget.open)}>
          <summary>Training configuration</summary>
          {configOpen && <pre>{configJson}</pre>}
        </details>
      )}
    </div>
  );
};
