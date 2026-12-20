import { useMemo, useState } from 'react';
import '../design/evidence.css';
import { PageHeader } from '../components/ui/PageHeader';
import { ViewState } from '../components/ui/ViewState';
import { ValidationSkeleton } from '../components/skeletons';
import { RefreshButton } from '../components/ui/RefreshButton';
import { DataTable } from '../components/ui/DataTable';
import { SectionHeader } from '../components/ui/SectionHeader';
import { ReportComparison } from '../features/validation/ReportComparison';
import {
  normalizeWindowMetrics,
  WindowConsistencyStrip,
  type WindowFilter,
} from '../features/validation/WindowConsistencyStrip';
import { LongTermValidationSection } from '../features/validation/LongTermValidationSection';
import { ThresholdGauge, type GaugeStatus } from '../features/evidence/ThresholdGauge';
import { fmtInt, fmtNum, fmtPct, fmtTimestamp, isFiniteNum } from '../features/evidence/evidence-format';
import { usePreferences } from '../contexts/PreferencesContext';
import { localizeGaugeStatus, localizeVerdict } from '../i18n/domain';
import { useBacktestReport, useLongTermOutlook } from '../hooks/useQueries';
import { DEFAULT_COPPER_SYMBOL } from '../config/instruments';

function verdictToneClass(verdict?: string | null): string {
  if (!verdict) return '';
  const upper = verdict.toUpperCase();
  if (upper.includes('PASS') || upper.includes('STRONG') || upper.includes('PROMOT') || upper.includes('OK')) {
    return 'cm-tone-good';
  }
  if (upper.includes('FAIL') || upper.includes('REJECT') || upper.includes('BREACH')) {
    return 'cm-tone-bad';
  }
  return 'cm-tone-copper';
}

export const ValidationPage = () => {
  const { readyLocale, t, fmt } = usePreferences();
  const { data, isLoading, isError, refetch, isFetching } = useBacktestReport();
  const longTerm = useLongTermOutlook(DEFAULT_COPPER_SYMBOL);
  const [windowFilter, setWindowFilter] = useState<WindowFilter>('all');

  const header = (
    <PageHeader
      eyebrow={t('validation.eyebrow')}
      title={t('validation.title')}
      description={
        <>
          {t('validation.desc')}
          {data?.report_date && (
            <span className="block">{t('validation.generated', { date: fmtTimestamp(data.report_date, readyLocale) })}</span>
          )}
        </>
      }
      actions={
        <>
          {data?.verdict && (
            <span className={`cm-filter-chip ${verdictToneClass(data.verdict)}`}>
              {t('validation.verdict')}: {localizeVerdict(data.verdict, readyLocale)}
            </span>
          )}
          <RefreshButton onClick={() => refetch()} busy={isFetching} />
        </>
      }
    />
  );

  const rawWindows = useMemo(
    () => (Array.isArray(data?.window_metrics) ? data.window_metrics : []),
    [data?.window_metrics],
  );
  const normalizedWindows = useMemo(() => normalizeWindowMetrics(rawWindows), [rawWindows]);
  const filteredWindows = useMemo(() => {
    if (windowFilter === 'da_below_50') {
      return normalizedWindows.filter((w) => w.da !== null && w.da < 0.5);
    }
    if (windowFilter === 'sharpe_below_0') {
      return normalizedWindows.filter((w) => w.sharpe !== null && w.sharpe < 0);
    }
    return normalizedWindows;
  }, [normalizedWindows, windowFilter]);

  if (isLoading) {
    return <ValidationSkeleton header={header} />;
  }

  // Empty-state (204-like) or real error
  const unavailablePayload = Boolean(
    data && 'available' in data && (data as unknown as Record<string, unknown>).available === false,
  );
  if (isError || !data || unavailablePayload) {
    const isRealError = isError && !data;
    return (
      <div className="cm-evidence-page space-y-6">
        {header}
        <ViewState
          kind={isRealError ? 'error' : 'empty'}
          title={isRealError ? t('validation.errTitle') : t('validation.emptyTitle')}
          description={isRealError ? t('validation.errDesc') : t('validation.emptyDesc')}
        />
      </div>
    );
  }

  const summary = data.summary_metrics ?? {};
  const theta = data.theta_comparison ?? {};

  // Both API-backed reports and the file-backed rolling-window report are valid.
  const da = summary.directional_accuracy ?? summary.mean_da;
  const sharpe = summary.sharpe_ratio ?? summary.mean_sharpe;
  const mae = summary.mae ?? summary.mean_mae;
  const rmse = summary.rmse;
  const vr = summary.variance_ratio ?? summary.mean_vr;
  const maeVsNaive = summary.mae_vs_naive_zero;
  const nWindows = summary.n_windows;
  const totalSamples = summary.total_samples;

  const daStatus: GaugeStatus = !isFiniteNum(da) ? 'N/A' : da >= 0.52 ? 'PASS' : 'FAIL';
  const sharpeStatus: GaugeStatus = !isFiniteNum(sharpe) ? 'N/A' : sharpe >= 0 ? 'PASS' : 'FAIL';
  const vrStatus: GaugeStatus = !isFiniteNum(vr)
    ? 'N/A'
    : vr >= 0.25 && vr <= 2.5
      ? 'PASS'
      : 'WARN';
  const maeNaiveStatus: GaugeStatus = !isFiniteNum(maeVsNaive)
    ? 'N/A'
    : maeVsNaive <= 1.0
      ? 'PASS'
      : maeVsNaive <= 1.12
        ? 'WARN'
        : 'FAIL';

  const hasProvenance = isFiniteNum(nWindows) || isFiniteNum(totalSamples) || Boolean(data.report_date);

  return (
    <div className="cm-evidence-page space-y-6">
      {header}

      {hasProvenance && (
        <div className="cm-ev-provenance cm-tabular" aria-label={t('validation.provenanceAria')}>
          {isFiniteNum(nWindows) && (
            <span className="cm-ev-provenance__item">{t('validation.windows')}: {fmtInt(nWindows, readyLocale)}</span>
          )}
          {isFiniteNum(totalSamples) && (
            <span className="cm-ev-provenance__item">{t('validation.samples')}: {fmtInt(totalSamples, readyLocale)}</span>
          )}
          {data.report_date && (
            <span className="cm-ev-provenance__item cm-ev-provenance__item--accent cm-mono">
              {t('validation.published')}: {fmtTimestamp(data.report_date, readyLocale)}
            </span>
          )}
        </div>
      )}

      <section>
        <SectionHeader
          eyebrow={t('validation.glanceEyebrow')}
          title={t('validation.glanceTitle')}
          description={t('validation.glanceDesc')}
        />
        <div className="cm-ev-frame">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{t('validation.da')}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(da) ? (da >= 0.52 ? 'good' : 'bad') : 'neutral'}`}>
                {fmtPct(da, 2, readyLocale)}
              </p>
              <ThresholdGauge
                value={da}
                domain={[0.3, 0.7]}
                min={0.52}
                tick={0.5}
                status={daStatus}
                lowLabel={fmt.pct(0.3, 0)}
                highLabel={fmt.pct(0.7, 0)}
                ariaLabel={t('validation.daAria', { status: localizeGaugeStatus(daStatus, readyLocale) })}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{t('validation.sharpe')}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(sharpe) ? (sharpe >= 0 ? 'good' : 'bad') : 'neutral'}`}>
                {fmtNum(sharpe, 3, readyLocale)}
              </p>
              <ThresholdGauge
                value={sharpe}
                domain={[-1.5, 2.0]}
                min={0}
                tick={0}
                status={sharpeStatus}
                lowLabel={fmt.num(-1.5, 1)}
                highLabel={fmt.num(2.0, 1, { signed: true })}
                ariaLabel={t('validation.sharpeAria', { status: localizeGaugeStatus(sharpeStatus, readyLocale) })}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{t('validation.vr')}</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(vr, 3, readyLocale)}</p>
              <ThresholdGauge
                value={vr}
                domain={[0, 3.0]}
                min={0.25}
                max={2.5}
                tick={1.0}
                status={vrStatus}
                lowLabel={fmt.num(0.0, 1)}
                highLabel={fmt.num(3.0, 1)}
                ariaLabel={t('validation.vrAria', { status: localizeGaugeStatus(vrStatus, readyLocale) })}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">MAE</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(mae, 4, readyLocale)}</p>
              <p className="cm-metric-hint">{t('validation.maeHint')}</p>
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">RMSE</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(rmse, 4, readyLocale)}</p>
              <p className="cm-metric-hint">{t('validation.rmseHint')}</p>
            </div>

            {isFiniteNum(maeVsNaive) && (
              <div className="cm-metric" data-cm-route-reveal="surface">
                <p className="cm-metric-label">{t('validation.maeNaive')}</p>
                <p
                  className={`cm-metric-value cm-tabular cm-tone-${
                    maeVsNaive <= 1.0 ? 'good' : maeVsNaive <= 1.12 ? 'neutral' : 'bad'
                  }`}
                >
                  {fmtNum(maeVsNaive, 3, readyLocale)}
                </p>
                <ThresholdGauge
                  value={maeVsNaive}
                  domain={[0.8, 1.25]}
                  max={1.12}
                  tick={1.0}
                  status={maeNaiveStatus}
                  lowLabel={fmt.num(0.8, 2)}
                  highLabel={fmt.num(1.25, 2)}
                  ariaLabel={t('validation.maeNaiveAria', { status: localizeGaugeStatus(maeNaiveStatus, readyLocale) })}
                />
                <p className="cm-metric-hint">{t('validation.maeNaiveHint')}</p>
              </div>
            )}
          </div>
        </div>
      </section>

      <ReportComparison data={theta} />

      {normalizedWindows.length > 0 && (
        <section>
          <SectionHeader
            title={t('validation.windowTitle', { count: normalizedWindows.length })}
            description={t('validation.windowDesc')}
          />
          <div className="cm-ev-frame">
            <WindowConsistencyStrip
              windows={normalizedWindows}
              filter={windowFilter}
              onFilterChange={setWindowFilter}
            />
            {filteredWindows.length > 0 ? (
              <DataTable caption={t('validation.windowCaption')}>
                <thead>
                  <tr>
                    <th scope="col">{t('validation.colWindow')}</th>
                    <th scope="col">{t('validation.colDa')}</th>
                    <th scope="col">{t('validation.colSharpe')}</th>
                    <th scope="col">MAE</th>
                    <th scope="col">RMSE</th>
                    <th scope="col">{t('validation.colVr')}</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredWindows.map((w) => (
                    <tr key={w.index}>
                      <th scope="row" className="cm-tabular">{w.label}</th>
                      <td
                        className={`cm-tabular ${
                          w.da !== null ? (w.da >= 0.5 ? 'cm-ev-cell--good' : 'cm-ev-cell--bad') : ''
                        }`}
                      >
                        {fmtPct(w.da, 2, readyLocale)}
                      </td>
                      <td
                        className={`cm-tabular ${
                          w.sharpe !== null
                            ? w.sharpe > 0
                              ? 'cm-ev-cell--good'
                              : w.sharpe < 0
                                ? 'cm-ev-cell--bad'
                                : ''
                            : ''
                        }`}
                      >
                        {fmtNum(w.sharpe, 3, readyLocale)}
                      </td>
                      <td className="cm-tabular">{fmtNum(w.mae, 4, readyLocale)}</td>
                      <td className="cm-tabular">{fmtNum(w.rmse, 4, readyLocale)}</td>
                      <td className="cm-tabular">{fmtNum(w.vr, 3, readyLocale)}</td>
                    </tr>
                  ))}
                </tbody>
              </DataTable>
            ) : (
              <p className="text-xs text-[var(--cm-muted)] px-5 py-6 m-0">
                {t('validation.noFilterMatchBefore')}<strong>{t('window.all')}</strong>{t('validation.noFilterMatchAfter')}
              </p>
            )}
          </div>
        </section>
      )}

      {/* Long-Term Structural Purged Walk-Forward Validation (fail-open) */}
      <LongTermValidationSection data={longTerm.data} />
    </div>
  );
};
