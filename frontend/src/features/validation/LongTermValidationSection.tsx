import { useMemo, useState } from 'react';
import { DataTable } from '../../components/ui/DataTable';
import { MetricCard as Stat } from '../../components/ui/MetricCard';
import { SectionHeader } from '../../components/ui/SectionHeader';
import { SegmentedTabs, type SegmentedTabOption } from '../../components/ui/SegmentedTabs';
import type { LongTermOutlookResponse, LongTermValidationSummary } from '../../types';
import {
  fmtInt,
  fmtIsoDate,
  fmtNum,
  fmtPct,
  horizonAnnualisationText,
  horizonWeeksText,
  isFiniteNum,
  orderHorizons,
} from '../evidence/evidence-format';

function buildDiagnosticItems(v: LongTermValidationSummary): Array<{ label: string; value: string }> {
  const items: Array<{ label: string; value: string }> = [];
  if (isFiniteNum(v.mae_vs_naive_zero)) items.push({ label: 'MAE vs 0', value: fmtNum(v.mae_vs_naive_zero, 3) });
  if (isFiniteNum(v.mae_vs_theta)) items.push({ label: 'MAE vs Theta', value: fmtNum(v.mae_vs_theta, 3) });
  if (isFiniteNum(v.pinball_skill_vs_empirical)) items.push({ label: 'Pinball Skill', value: fmtNum(v.pinball_skill_vs_empirical, 3) });
  if (isFiniteNum(v.crps_skill)) items.push({ label: 'CRPS Skill', value: fmtNum(v.crps_skill, 3) });
  if (isFiniteNum(v.cc_p_value)) items.push({ label: 'CC p-value', value: fmtNum(v.cc_p_value, 4) });
  if (isFiniteNum(v.pt_p_value)) items.push({ label: 'PT p-value', value: fmtNum(v.pt_p_value, 4) });
  if (isFiniteNum(v.cw_p_value)) items.push({ label: 'CW p-value', value: fmtNum(v.cw_p_value, 4) });
  if (isFiniteNum(v.brier_score)) items.push({ label: 'Brier Score', value: fmtNum(v.brier_score, 4) });
  if (isFiniteNum(v.quantile_crossing_rate)) items.push({ label: 'Crossing Rate', value: fmtPct(v.quantile_crossing_rate, 2) });
  if (isFiniteNum(v.r2_zero)) items.push({ label: 'R² (zero)', value: fmtNum(v.r2_zero, 3) });
  return items;
}

export function LongTermValidationSection({ data }: { data?: LongTermOutlookResponse | null }) {
  const horizonKeys = useMemo(() => {
    if (!data?.validation) return [];
    return orderHorizons(Object.keys(data.validation).filter((k) => Boolean(data.validation[k])));
  }, [data]);

  const [selected, setSelected] = useState<string>('');
  const activeKey = horizonKeys.includes(selected) ? selected : horizonKeys[0] ?? '';

  if (!horizonKeys.length || !data?.validation) return null;

  const v = data.validation[activeKey];
  if (!v) return null;

  const tabOptions: SegmentedTabOption<string>[] = horizonKeys.map((key) => ({
    value: key,
    label: `${key}`,
    badge: horizonWeeksText(key),
  }));

  const diagnostics = buildDiagnosticItems(v);
  const annLabel = horizonAnnualisationText(activeKey);
  const reasons = v.quality_gate_reasons ?? [];
  const warnings = v.quality_gate_warnings ?? [];
  const hasRealHit = isFiniteNum(v.real_hit_40) || isFiniteNum(v.tiny_false_hit_rate);

  return (
    <section aria-label="Long-term purged walk-forward validation">
      <SectionHeader
        eyebrow="STRUCTURAL / PURGED WALK-FORWARD"
        title="Long-term validation (20D / 60D / 120D)"
        description="Non-overlapping horizon slices with explicit purge gaps to prevent target overlap leakage. Kept strictly separate from 5D TFT-ASRO backtests."
      />

      <div className="cm-ev-frame">
        <div className="cm-ev-band-head">
          <SegmentedTabs
            value={activeKey}
            onChange={setSelected}
            options={tabOptions}
            ariaLabel="Long-term validation horizon"
            variant="pill"
            size="sm"
          />
          <div className="flex flex-wrap items-center gap-1.5 cm-tabular">
            {isFiniteNum(v.purge_gap_weeks) && (
              <span className="cm-ev-pill">Purge gap: {v.purge_gap_weeks}w</span>
            )}
            {annLabel && <span className="cm-ev-pill cm-ev-pill--forecast">{annLabel}</span>}
            {isFiniteNum(v.n_folds) && <span className="cm-ev-pill">{v.n_folds} folds</span>}
            {isFiniteNum(v.n_non_overlapping_samples) && (
              <span className="cm-ev-pill">NoOv n={fmtInt(v.n_non_overlapping_samples)}</span>
            )}
            {typeof v.quality_gate_passed === 'boolean' && (
              <span className={`cm-ev-pill ${v.quality_gate_passed ? 'cm-ev-pill--good' : 'cm-ev-pill--bad'}`}>
                {v.quality_gate_passed ? 'Passed' : 'Failed'}
              </span>
            )}
          </div>
        </div>

        {/* Horizon KPI hairline band */}
        <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--auto">
          <Stat
            label="NoOv DA"
            value={fmtPct(v.non_overlapping_da, 2)}
            tone={isFiniteNum(v.non_overlapping_da) ? (v.non_overlapping_da >= 0.5 ? 'good' : 'bad') : 'neutral'}
            hint={
              isFiniteNum(v.theta_directional_accuracy)
                ? `Theta DA ${fmtPct(v.theta_directional_accuracy, 1)}`
                : 'Non-overlapping directional accuracy'
            }
          />
          <Stat
            label="NoOv Sharpe"
            value={fmtNum(v.non_overlapping_sharpe, 2)}
            tone={isFiniteNum(v.non_overlapping_sharpe) ? (v.non_overlapping_sharpe >= 0 ? 'good' : 'bad') : 'neutral'}
            hint={annLabel ? `Non-overlapping risk ratio (${annLabel})` : 'Non-overlapping Sharpe'}
          />
          <Stat
            label="PI80 Coverage"
            value={fmtPct(v.pi80_coverage, 1)}
            tone={
              isFiniteNum(v.pi80_coverage)
                ? v.pi80_coverage >= 0.65 && v.pi80_coverage <= 0.95
                  ? 'good'
                  : 'bad'
                : 'neutral'
            }
            hint={isFiniteNum(v.pi50_coverage) ? `PI50 coverage ${fmtPct(v.pi50_coverage, 1)}` : '80% band hit rate'}
          />
          {hasRealHit && (
            <Stat
              label="RealHit40 / TinyFalse"
              value={`${fmtPct(v.real_hit_40, 1)} / ${fmtPct(v.tiny_false_hit_rate, 1)}`}
              tone={
                isFiniteNum(v.tiny_false_hit_rate)
                  ? v.tiny_false_hit_rate <= 0.25
                    ? 'good'
                    : 'neutral'
                  : 'neutral'
              }
              hint="Anti-TinyBenchmaxxing directional quality"
            />
          )}
          {isFiniteNum(v.quality_gate_score) && (
            <Stat
              label="Quality Gate Score"
              value={fmtNum(v.quality_gate_score, 2)}
              tone={
                typeof v.quality_gate_passed === 'boolean'
                  ? v.quality_gate_passed
                    ? 'good'
                    : 'bad'
                  : 'neutral'
              }
              hint={
                isFiniteNum(v.n_purged_oos_samples)
                  ? `${fmtInt(v.n_purged_oos_samples)} purged OOS samples`
                  : 'Composite horizon validation score'
              }
            />
          )}
        </div>

        {/* Scientific diagnostics (flush hairline strip, only finite fields rendered) */}
        {diagnostics.length > 0 && (
          <div className="cm-ev-band">
            <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[var(--cm-muted)] px-5 py-2.5 bg-[var(--cm-surface-subtle)] border-b border-[var(--cm-border-subtle)] m-0">
              Scientific diagnostics
            </p>
            <dl className="cm-ev-hairline-grid cm-ev-hairline-grid--diag m-0">
              {diagnostics.map((item) => (
                <div key={item.label} className="cm-ev-diag-item">
                  <dt>{item.label}</dt>
                  <dd className="cm-tabular">{item.value}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}

        {/* Purged fold table */}
        {Array.isArray(v.folds) && v.folds.length > 0 && (
          <div className="cm-ev-band">
            <DataTable
              caption={`Purged walk-forward folds for the ${activeKey} structural horizon. Purge gap removes overlapping target windows between train and test partitions.`}
            >
              <thead>
                <tr>
                  <th scope="col">Fold</th>
                  <th scope="col">Test Period</th>
                  <th scope="col">Samples (NoOv)</th>
                  <th scope="col">NoOv DA</th>
                  <th scope="col">Sharpe</th>
                  <th scope="col">MAE vs 0</th>
                  <th scope="col">MAE vs Theta</th>
                  <th scope="col">PI80</th>
                  <th scope="col">Brier</th>
                </tr>
              </thead>
              <tbody>
                {v.folds.map((fold, idx) => (
                  <tr key={fold.fold_index ?? idx}>
                    <th scope="row" className="cm-tabular">
                      {fold.fold_index ?? idx + 1}
                    </th>
                    <td className="cm-mono cm-tabular whitespace-nowrap">
                      {fmtIsoDate(fold.test_start)} → {fmtIsoDate(fold.test_end)}
                    </td>
                    <td className="cm-tabular">
                      {fmtInt(fold.n_test)} ({fmtInt(fold.n_non_overlapping)})
                    </td>
                    <td
                      className={`cm-tabular ${
                        isFiniteNum(fold.non_overlapping_da)
                          ? fold.non_overlapping_da >= 0.5
                            ? 'cm-ev-cell--good'
                            : 'cm-ev-cell--bad'
                          : ''
                      }`}
                    >
                      {fmtPct(fold.non_overlapping_da, 1)}
                    </td>
                    <td
                      className={`cm-tabular ${
                        isFiniteNum(fold.sharpe_ratio)
                          ? fold.sharpe_ratio >= 0
                            ? 'cm-ev-cell--good'
                            : 'cm-ev-cell--bad'
                          : ''
                      }`}
                    >
                      {fmtNum(fold.sharpe_ratio, 2)}
                    </td>
                    <td className="cm-tabular">{fmtNum(fold.mae_vs_naive_zero, 3)}</td>
                    <td className="cm-tabular">{fmtNum(fold.mae_vs_theta, 3)}</td>
                    <td className="cm-tabular">{fmtPct(fold.pi80_coverage, 1)}</td>
                    <td className="cm-tabular">{fmtNum(fold.brier_score, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </DataTable>
          </div>
        )}

        {(reasons.length > 0 || warnings.length > 0) && (
          <details className="cm-data-disclosure">
            <summary>
              Horizon gate notes &amp; warnings ({reasons.length + warnings.length})
            </summary>
            <div className="space-y-3 py-3 text-xs">
              {reasons.length > 0 && (
                <div>
                  <p className="cm-ev-callout-label cm-tone-copper">Gate Reasons</p>
                  <ul className="cm-ev-banner__list list-disc">
                    {reasons.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}
              {warnings.length > 0 && (
                <div>
                  <p className="cm-ev-callout-label cm-tone-copper">Warnings</p>
                  <ul className="cm-ev-banner__list list-disc">
                    {warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </details>
        )}
      </div>
    </section>
  );
}
