import { useMemo, useState } from 'react';
import { DataTable } from '../../components/ui/DataTable';
import { SectionHeader } from '../../components/ui/SectionHeader';
import { isFiniteNum } from '../evidence/evidence-format';

const format = (value: unknown, percent = false) =>
  isFiniteNum(value) ? (percent ? `${(value * 100).toFixed(2)}%` : value.toFixed(4)) : '—';

interface ComparisonMetric {
  label: string;
  tft: unknown;
  theta: unknown;
  percent?: boolean;
  reading: string;
}

/** Renders only comparison fields actually emitted by the backend. No inferred winner. */
export function ReportComparison({ data }: { data: Record<string, unknown> }) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const detailsJson = useMemo(() => (detailsOpen ? JSON.stringify(data, null, 2) : ''), [data, detailsOpen]);
  const metrics: ComparisonMetric[] = [
    { label: 'Direction accuracy', tft: data.tft_da, theta: data.theta_da, percent: true, reading: 'Higher is better' },
    { label: 'Sharpe ratio', tft: data.tft_sharpe, theta: data.theta_sharpe, reading: 'Higher is better' },
    { label: 'MAE', tft: data.tft_mae, theta: data.theta_mae, reading: 'Lower is better' },
  ];
  const available = metrics.some((metric) => isFiniteNum(metric.tft) || isFiniteNum(metric.theta));
  const paired = metrics.filter((metric) => isFiniteNum(metric.tft) && isFiniteNum(metric.theta));

  if (!Object.keys(data).length) return null;

  const formatDelta = (tft: number, theta: number, percent?: boolean) => {
    const diff = tft - theta;
    if (percent) {
      const pp = diff * 100;
      const sign = pp > 0 ? '+' : '';
      return `Δ ${sign}${pp.toFixed(2)} pp`;
    }
    const sign = diff > 0 ? '+' : '';
    return `Δ ${sign}${diff.toFixed(4)}`;
  };

  return (
    <section>
      <SectionHeader
        title={available ? 'Against the Theta baseline' : 'Baseline comparison'}
        description={
          available
            ? 'Compare the reported model and baseline values on the same metric. A missing value is shown as a dash.'
            : 'The published comparison is available in the report details below.'
        }
      />

      {available && (
        <div className={`cm-ev-frame ${paired.length > 0 ? 'cm-ev-split-compare' : ''}`}>
          <div className="min-w-0">
            <DataTable caption="Reported TFT-ASRO and Theta baseline metrics. Values are from the same comparison report; no new winner or horizon is inferred.">
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col">TFT-ASRO</th>
                  <th scope="col">Theta</th>
                  <th scope="col">Reading guide</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((metric) => (
                  <tr key={metric.label}>
                    <th scope="row">{metric.label}</th>
                    <td className="cm-tabular">{format(metric.tft, metric.percent)}</td>
                    <td className="cm-tabular">{format(metric.theta, metric.percent)}</td>
                    <td className="text-[var(--cm-muted)]">{metric.reading}</td>
                  </tr>
                ))}
              </tbody>
            </DataTable>
          </div>

          {paired.length > 0 && (
            <div className="cm-ev-pane cm-ev-pane--subtle flex flex-col justify-center gap-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--cm-muted)] pb-2 border-b border-[var(--cm-border-subtle)]">
                <span className="uppercase tracking-[0.1em] font-semibold">Paired visual scale</span>
                <span className="inline-flex items-center gap-3.5">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-1.5 rounded-[1px] bg-[var(--cm-forecast)]" aria-hidden="true" />
                    TFT-ASRO
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-1.5 rounded-[1px] bg-[var(--cm-muted)]" aria-hidden="true" />
                    Theta
                  </span>
                </span>
              </div>

              <div>
                {paired.map((metric) => {
                  const tftVal = metric.tft as number;
                  const thetaVal = metric.theta as number;
                  const lo = Math.min(0, tftVal, thetaVal);
                  const hi = metric.percent ? Math.max(1, tftVal, thetaVal) : Math.max(0.0001, tftVal, thetaVal);
                  const span = hi - lo > 0 ? hi - lo : 1;
                  const tftScale = Math.max(0, Math.min(1, (tftVal - lo) / span));
                  const thetaScale = Math.max(0, Math.min(1, (thetaVal - lo) / span));

                  return (
                    <div key={metric.label} className="cm-ev-pairbar-row">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="text-[var(--cm-text)] font-medium">{metric.label}</span>
                        <span className="cm-tabular text-[var(--cm-muted)]">
                          {formatDelta(tftVal, thetaVal, metric.percent)}
                        </span>
                      </div>
                      <div className="space-y-1.5" aria-hidden="true">
                        <div className="cm-ev-pairbar-track">
                          <span
                            className="cm-ev-pairbar-fill cm-ev-pairbar-fill--tft"
                            style={{ transform: `scaleX(${tftScale.toFixed(4)})` }}
                          />
                        </div>
                        <div className="cm-ev-pairbar-track">
                          <span
                            className="cm-ev-pairbar-fill cm-ev-pairbar-fill--theta"
                            style={{ transform: `scaleX(${thetaScale.toFixed(4)})` }}
                          />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      <details
        className="cm-data-disclosure mt-4"
        onToggle={(e) => setDetailsOpen(e.currentTarget.open)}
      >
        <summary>Comparison report details</summary>
        {detailsOpen && <pre>{detailsJson}</pre>}
      </details>
    </section>
  );
}
