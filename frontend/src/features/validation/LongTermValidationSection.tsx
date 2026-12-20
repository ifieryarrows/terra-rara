import { useMemo, useState } from 'react';
import { DataTable } from '../../components/ui/DataTable';
import { MetricCard as Stat } from '../../components/ui/MetricCard';
import { SectionHeader } from '../../components/ui/SectionHeader';
import { SegmentedTabs, type SegmentedTabOption } from '../../components/ui/SegmentedTabs';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeGateNote } from '../../i18n/domain';
import type { Locale, TranslationKey } from '../../i18n/translations';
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

function buildDiagnosticItems(
  v: LongTermValidationSummary,
  locale: Locale,
  t: (k: TranslationKey) => string,
): Array<{ label: string; value: string }> {
  const items: Array<{ label: string; value: string }> = [];
  if (isFiniteNum(v.mae_vs_naive_zero)) items.push({ label: locale === 'tr' ? 'MAE / 0' : 'MAE vs 0', value: fmtNum(v.mae_vs_naive_zero, 3, locale) });
  if (isFiniteNum(v.mae_vs_theta)) items.push({ label: locale === 'tr' ? 'MAE / Theta' : 'MAE vs Theta', value: fmtNum(v.mae_vs_theta, 3, locale) });
  if (isFiniteNum(v.pinball_skill_vs_empirical)) items.push({ label: t('ltVal.diag.pinball'), value: fmtNum(v.pinball_skill_vs_empirical, 3, locale) });
  if (isFiniteNum(v.crps_skill)) items.push({ label: t('ltVal.diag.crps'), value: fmtNum(v.crps_skill, 3, locale) });
  if (isFiniteNum(v.cc_p_value)) items.push({ label: t('ltVal.diag.ccP'), value: fmtNum(v.cc_p_value, 4, locale) });
  if (isFiniteNum(v.pt_p_value)) items.push({ label: t('ltVal.diag.ptP'), value: fmtNum(v.pt_p_value, 4, locale) });
  if (isFiniteNum(v.cw_p_value)) items.push({ label: t('ltVal.diag.cwP'), value: fmtNum(v.cw_p_value, 4, locale) });
  if (isFiniteNum(v.brier_score)) items.push({ label: t('ltVal.diag.brier'), value: fmtNum(v.brier_score, 4, locale) });
  if (isFiniteNum(v.quantile_crossing_rate)) items.push({ label: t('ltVal.diag.crossing'), value: fmtPct(v.quantile_crossing_rate, 2, locale) });
  if (isFiniteNum(v.r2_zero)) items.push({ label: t('ltVal.diag.r2Zero'), value: fmtNum(v.r2_zero, 3, locale) });
  return items;
}

export function LongTermValidationSection({ data }: { data?: LongTermOutlookResponse | null }) {
  const { readyLocale, t, fmt } = usePreferences();
  const horizonKeys = useMemo(() => {
    if (!data?.validation) return [];
    return orderHorizons(Object.keys(data.validation).filter((k) => Boolean(data.validation[k])));
  }, [data]);

  const [selected, setSelected] = useState<string>('');
  const activeKey = horizonKeys.includes(selected) ? selected : horizonKeys[0] ?? '';

  if (!horizonKeys.length || !data?.validation) return null;

  const v = data.validation[activeKey];
  if (!v) return null;

  const daySuffix = t('chart.daySuffix');
  const displayKey = activeKey.replace('D', daySuffix);
  const tabOptions: SegmentedTabOption<string>[] = horizonKeys.map((key) => ({
    value: key,
    label: key.replace('D', daySuffix),
    badge: horizonWeeksText(key, readyLocale, t),
  }));

  const diagnostics = buildDiagnosticItems(v, readyLocale, t);
  const annLabel = horizonAnnualisationText(activeKey);
  const reasons = v.quality_gate_reasons ?? [];
  const warnings = v.quality_gate_warnings ?? [];
  const hasRealHit = isFiniteNum(v.real_hit_40) || isFiniteNum(v.tiny_false_hit_rate);

  return (
    <section aria-label={t('ltVal.aria')}>
      <SectionHeader
        eyebrow={t('ltVal.eyebrow')}
        title={t('ltVal.title')}
        description={t('ltVal.desc')}
      />

      <div className="cm-ev-frame">
        <div className="cm-ev-band-head">
          <SegmentedTabs
            value={activeKey}
            onChange={setSelected}
            options={tabOptions}
            ariaLabel={t('ltVal.horizonAria')}
            variant="pill"
            size="sm"
          />
          <div className="flex flex-wrap items-center gap-1.5 cm-tabular">
            {isFiniteNum(v.purge_gap_weeks) && (
              <span className="cm-ev-pill">{t('ltVal.purgeGap', { w: v.purge_gap_weeks })}</span>
            )}
            {annLabel && <span className="cm-ev-pill cm-ev-pill--forecast">{annLabel}</span>}
            {isFiniteNum(v.n_folds) && <span className="cm-ev-pill">{t('ltVal.folds', { n: v.n_folds })}</span>}
            {isFiniteNum(v.n_non_overlapping_samples) && (
              <span className="cm-ev-pill">NoOv n={fmtInt(v.n_non_overlapping_samples, readyLocale)}</span>
            )}
            {typeof v.quality_gate_passed === 'boolean' && (
              <span className={`cm-ev-pill ${v.quality_gate_passed ? 'cm-ev-pill--good' : 'cm-ev-pill--bad'}`}>
                {v.quality_gate_passed ? t('common.passed') : t('common.failed')}
              </span>
            )}
          </div>
        </div>

        {/* Horizon KPI hairline band */}
        <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--auto">
          <Stat
            label="NoOv DA"
            value={fmtPct(v.non_overlapping_da, 2, readyLocale)}
            tone={isFiniteNum(v.non_overlapping_da) ? (v.non_overlapping_da >= 0.5 ? 'good' : 'bad') : 'neutral'}
            hint={
              isFiniteNum(v.theta_directional_accuracy)
                ? `Theta DA ${fmtPct(v.theta_directional_accuracy, 1, readyLocale)}`
                : t('ltVal.noOvDaHint')
            }
          />
          <Stat
            label="NoOv Sharpe"
            value={fmtNum(v.non_overlapping_sharpe, 2, readyLocale)}
            tone={isFiniteNum(v.non_overlapping_sharpe) ? (v.non_overlapping_sharpe >= 0 ? 'good' : 'bad') : 'neutral'}
            hint={annLabel ? t('ltVal.noOvSharpeHint', { ann: annLabel }) : t('ltVal.noOvSharpeHintPlain')}
          />
          <Stat
            label={t('ltVal.pi80Coverage')}
            value={fmtPct(v.pi80_coverage, 1, readyLocale)}
            tone={
              isFiniteNum(v.pi80_coverage)
                ? v.pi80_coverage >= 0.65 && v.pi80_coverage <= 0.95
                  ? 'good'
                  : 'bad'
                : 'neutral'
            }
            hint={isFiniteNum(v.pi50_coverage) ? t('ltVal.pi50Hint', { pct: fmtPct(v.pi50_coverage, 1, readyLocale) }) : t('ltVal.pi80HintPlain')}
          />
          {hasRealHit && (
            <Stat
              label="RealHit40 / TinyFalse"
              value={`${fmtPct(v.real_hit_40, 1, readyLocale)} / ${fmtPct(v.tiny_false_hit_rate, 1, readyLocale)}`}
              tone={
                isFiniteNum(v.tiny_false_hit_rate)
                  ? v.tiny_false_hit_rate <= 0.25
                    ? 'good'
                    : 'neutral'
                  : 'neutral'
              }
              hint={t('ltVal.realHitHint')}
            />
          )}
          {isFiniteNum(v.quality_gate_score) && (
            <Stat
              label={t('ltVal.gateScoreLabel')}
              value={fmtNum(v.quality_gate_score, 2, readyLocale)}
              tone={
                typeof v.quality_gate_passed === 'boolean'
                  ? v.quality_gate_passed
                    ? 'good'
                    : 'bad'
                  : 'neutral'
              }
              hint={
                isFiniteNum(v.n_purged_oos_samples)
                  ? t('ltVal.oosSamples', { n: fmt.int(v.n_purged_oos_samples) })
                  : t('ltVal.gateScorePlain')
              }
            />
          )}
        </div>

        {/* Scientific diagnostics (flush hairline strip, only finite fields rendered) */}
        {diagnostics.length > 0 && (
          <div className="cm-ev-band">
            <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[var(--cm-muted)] px-5 py-2.5 bg-[var(--cm-surface-subtle)] border-b border-[var(--cm-border-subtle)] m-0">
              {t('ltVal.diagnosticsTitle')}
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
              caption={t('ltVal.tableCaption', { key: displayKey })}
            >
              <thead>
                <tr>
                  <th scope="col">{t('ltVal.colFold')}</th>
                  <th scope="col">{t('ltVal.colPeriod')}</th>
                  <th scope="col">{t('ltVal.colSamples')}</th>
                  <th scope="col">NoOv DA</th>
                  <th scope="col">{t('validation.colSharpe')}</th>
                  <th scope="col">{readyLocale === 'tr' ? 'MAE / 0' : 'MAE vs 0'}</th>
                  <th scope="col">{readyLocale === 'tr' ? 'MAE / Theta' : 'MAE vs Theta'}</th>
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
                      {fmtInt(fold.n_test, readyLocale)} ({fmtInt(fold.n_non_overlapping, readyLocale)})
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
                      {fmtPct(fold.non_overlapping_da, 1, readyLocale)}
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
                      {fmtNum(fold.sharpe_ratio, 2, readyLocale)}
                    </td>
                    <td className="cm-tabular">{fmtNum(fold.mae_vs_naive_zero, 3, readyLocale)}</td>
                    <td className="cm-tabular">{fmtNum(fold.mae_vs_theta, 3, readyLocale)}</td>
                    <td className="cm-tabular">{fmtPct(fold.pi80_coverage, 1, readyLocale)}</td>
                    <td className="cm-tabular">{fmtNum(fold.brier_score, 3, readyLocale)}</td>
                  </tr>
                ))}
              </tbody>
            </DataTable>
          </div>
        )}

        {(reasons.length > 0 || warnings.length > 0) && (
          <details className="cm-data-disclosure">
            <summary>
              {t('ltVal.notesSummary', { count: reasons.length + warnings.length })}
            </summary>
            <div className="space-y-3 py-3 text-xs">
              {reasons.length > 0 && (
                <div>
                  <p className="cm-ev-callout-label cm-tone-copper">{t('ltVal.gateReasons')}</p>
                  <ul className="cm-ev-banner__list list-disc">
                    {reasons.map((r, i) => (
                      <li key={i}>{localizeGateNote(r, readyLocale)}</li>
                    ))}
                  </ul>
                </div>
              )}
              {warnings.length > 0 && (
                <div>
                  <p className="cm-ev-callout-label cm-tone-copper">{t('ltVal.warnings')}</p>
                  <ul className="cm-ev-banner__list list-disc">
                    {warnings.map((w, i) => (
                      <li key={i}>{localizeGateNote(w, readyLocale)}</li>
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
