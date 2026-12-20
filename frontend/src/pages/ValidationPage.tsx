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
  const { locale, t } = usePreferences();
  const tr = locale === 'tr';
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
            <span className="block">Report generated {fmtTimestamp(data.report_date)}</span>
          )}
        </>
      }
      actions={
        <>
          {data?.verdict && (
            <span className={`cm-filter-chip ${verdictToneClass(data.verdict)}`}>
              {t('validation.verdict')}: {data.verdict}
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
          title={isRealError ? 'The validation report could not be loaded' : 'No backtest report available yet'}
          description={
            isRealError
              ? 'Check again to retrieve the report. Other research views remain available.'
              : 'Published out-of-sample results and baseline comparisons will appear here when a report is available.'
          }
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
        <div className="cm-ev-provenance cm-tabular" aria-label={tr ? 'Rapor kaynağı' : 'Report provenance'}>
          {isFiniteNum(nWindows) && (
            <span className="cm-ev-provenance__item">{tr ? 'Pencere' : 'Windows'}: {fmtInt(nWindows)}</span>
          )}
          {isFiniteNum(totalSamples) && (
            <span className="cm-ev-provenance__item">{tr ? 'Örneklem' : 'Samples'}: {fmtInt(totalSamples)}</span>
          )}
          {data.report_date && (
            <span className="cm-ev-provenance__item cm-ev-provenance__item--accent cm-mono">
              {tr ? 'Yayın' : 'Published'}: {fmtTimestamp(data.report_date)}
            </span>
          )}
        </div>
      )}

      <section>
        <SectionHeader
          eyebrow={tr ? 'ÖRNEKLEM DIŞI KANITLAR' : 'OUT-OF-SAMPLE EVIDENCE'}
          title={tr ? 'Doğrulama özeti' : 'Validation at a glance'}
          description={tr
            ? 'Önce toplu sonuçları okuyun, ardından baz model ve tekil pencereleri karşılaştırın.'
            : 'Read aggregate results first, then compare the baseline and individual windows. Metrics retain the horizon and aggregation of the published report.'}
        />
        <div className="cm-ev-frame">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{tr ? 'Yön Doğruluğu' : 'Directional Accuracy'}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(da) ? (da >= 0.52 ? 'good' : 'bad') : 'neutral'}`}>
                {fmtPct(da)}
              </p>
              <ThresholdGauge
                value={da}
                domain={[0.3, 0.7]}
                min={0.52}
                tick={0.5}
                status={daStatus}
                lowLabel="30%"
                highLabel="70%"
                ariaLabel={`Directional accuracy status ${daStatus}`}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{tr ? 'Sharpe Oranı' : 'Sharpe Ratio'}</p>
              <p className={`cm-metric-value cm-tabular cm-tone-${isFiniteNum(sharpe) ? (sharpe >= 0 ? 'good' : 'bad') : 'neutral'}`}>
                {fmtNum(sharpe, 3)}
              </p>
              <ThresholdGauge
                value={sharpe}
                domain={[-1.5, 2.0]}
                min={0}
                tick={0}
                status={sharpeStatus}
                lowLabel="-1.5"
                highLabel="+2.0"
                ariaLabel={`Sharpe ratio status ${sharpeStatus}`}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">{tr ? 'Varyans Oranı' : 'Variance Ratio'}</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(vr, 3)}</p>
              <ThresholdGauge
                value={vr}
                domain={[0, 3.0]}
                min={0.25}
                max={2.5}
                tick={1.0}
                status={vrStatus}
                lowLabel="0.0"
                highLabel="3.0"
                ariaLabel={`Variance ratio status ${vrStatus}`}
              />
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">MAE</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(mae, 4)}</p>
              <p className="cm-metric-hint">{tr ? 'Ortalama mutlak tahmin hatası; düşük iyidir' : 'Average absolute prediction error; lower is better'}</p>
            </div>

            <div className="cm-metric" data-cm-route-reveal="surface">
              <p className="cm-metric-label">RMSE</p>
              <p className="cm-metric-value cm-tabular cm-tone-neutral">{fmtNum(rmse, 4)}</p>
              <p className="cm-metric-hint">{tr ? 'Büyük sapmaları daha ağır cezalandıran hata ölçütü' : 'Error measure that weighs larger misses more heavily'}</p>
            </div>

            {isFiniteNum(maeVsNaive) && (
              <div className="cm-metric" data-cm-route-reveal="surface">
                <p className="cm-metric-label">{tr ? 'MAE / Naive' : 'MAE vs Naive'}</p>
                <p
                  className={`cm-metric-value cm-tabular cm-tone-${
                    maeVsNaive <= 1.0 ? 'good' : maeVsNaive <= 1.12 ? 'neutral' : 'bad'
                  }`}
                >
                  {fmtNum(maeVsNaive, 3)}
                </p>
                <ThresholdGauge
                  value={maeVsNaive}
                  domain={[0.8, 1.25]}
                  max={1.12}
                  tick={1.0}
                  status={maeNaiveStatus}
                  lowLabel="0.80"
                  highLabel="1.25"
                  ariaLabel={`MAE vs naive zero status ${maeNaiveStatus}`}
                />
                <p className="cm-metric-hint">Zero-baseline error ratio · lower is better</p>
              </div>
            )}
          </div>
        </div>
      </section>

      <ReportComparison data={theta} />

      {normalizedWindows.length > 0 && (
        <section>
          <SectionHeader
            title={`Window-by-window results (${normalizedWindows.length})`}
            description="Look for consistency across evaluation windows. The table scrolls horizontally on smaller screens."
          />
          <div className="cm-ev-frame">
            <WindowConsistencyStrip
              windows={normalizedWindows}
              filter={windowFilter}
              onFilterChange={setWindowFilter}
            />
            {filteredWindows.length > 0 ? (
              <DataTable caption="Out-of-sample results by validation window. MAE is average absolute error; RMSE weighs large errors more heavily. Variance ratio compares predicted and observed variability.">
                <thead>
                  <tr>
                    <th scope="col">Window</th>
                    <th scope="col">Direction accuracy</th>
                    <th scope="col">Sharpe</th>
                    <th scope="col">MAE</th>
                    <th scope="col">RMSE</th>
                    <th scope="col">Variance ratio</th>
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
                        {fmtPct(w.da)}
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
                        {fmtNum(w.sharpe, 3)}
                      </td>
                      <td className="cm-tabular">{fmtNum(w.mae, 4)}</td>
                      <td className="cm-tabular">{fmtNum(w.rmse, 4)}</td>
                      <td className="cm-tabular">{fmtNum(w.vr, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </DataTable>
            ) : (
              <p className="text-xs text-[var(--cm-muted)] px-5 py-6 m-0">
                No windows match the active filter. Select <strong>All</strong> to view every window.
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
