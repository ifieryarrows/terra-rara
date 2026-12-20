import { SectionHeader } from '../../components/ui/SectionHeader';
import type { LongTermEnsembleComponents, LongTermOutlookResponse } from '../../types';
import {
  fmtIsoDate,
  fmtInt,
  fmtNum,
  fmtPct,
  horizonAnnualisationText,
  horizonWeeksText,
  isFiniteNum,
  orderHorizons,
} from './evidence-format';

interface WeightSegment {
  key: string;
  label: string;
  weight: number;
  className: string;
}

function buildWeightSegments(components?: LongTermEnsembleComponents): WeightSegment[] {
  if (!components) return [];
  const candidates: Array<{ key: string; label: string; weight?: number | null; className: string }> = [
    { key: 'tabm', label: 'TabM-Quantile', weight: components.tabm_weight, className: 'cm-ev-seg--tabm' },
    { key: 'lgbm', label: 'LightGBM', weight: components.lgbm_weight, className: 'cm-ev-seg--lgbm' },
    { key: 'ridge', label: 'RidgeCV', weight: components.macro_ridge_weight, className: 'cm-ev-seg--ridge' },
    { key: 'theta', label: 'Theta', weight: components.theta_weight, className: 'cm-ev-seg--theta' },
  ];
  const hasTabmOrLgbm = isFiniteNum(components.tabm_weight) || isFiniteNum(components.lgbm_weight);
  if (!hasTabmOrLgbm) {
    if (isFiniteNum(components.mlp_weight) && components.mlp_weight > 0) {
      candidates.push({ key: 'mlp', label: 'MLP', weight: components.mlp_weight, className: 'cm-ev-seg--tabm' });
    }
    if (isFiniteNum(components.tree_weight) && components.tree_weight > 0) {
      candidates.push({ key: 'tree', label: 'Tree', weight: components.tree_weight, className: 'cm-ev-seg--lgbm' });
    }
  }
  return candidates.filter((seg): seg is WeightSegment => isFiniteNum(seg.weight) && seg.weight > 0);
}

export function StructuralCommitteeCard({ data }: { data?: LongTermOutlookResponse | null }) {
  if (!data || data.status !== 'ok' || !data.available_horizons?.length) return null;

  const horizons = orderHorizons(data.available_horizons).filter((key) => Boolean(data.horizons?.[key]));
  if (!horizons.length) return null;

  const dw = data.data_window;

  const feedFlag = (label: string, enabled?: boolean) => {
    if (enabled === undefined) {
      return (
        <span key={label} className="cm-ev-pill">
          <span className="cm-ev-dot" aria-hidden="true" />
          {label}: —
        </span>
      );
    }
    return (
      <span key={label} className={`cm-ev-pill ${enabled ? 'cm-ev-pill--good' : 'cm-ev-pill--warn'}`}>
        <span className={`cm-ev-dot ${enabled ? 'cm-ev-dot--good' : 'cm-ev-dot--warn'}`} aria-hidden="true" />
        {label}: {enabled ? 'On' : 'Off'}
      </span>
    );
  };

  return (
    <section>
      <SectionHeader
        eyebrow="STRUCTURAL / 20D · 60D · 120D"
        title="Long-term committee engine"
        description={
          <>
            Separate monthly-to-semiannual ensemble weights and purged walk-forward diagnostics. Kept distinct from the 5D TFT-ASRO strategy above.
            {data.model_version && (
              <span className="cm-ev-pill cm-mono ml-2">{data.model_version}</span>
            )}
          </>
        }
      />

      <div className="cm-ev-frame">
        <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
          {horizons.map((key) => {
            const forecast = data.horizons[key];
            const components = forecast?.components;
            const validation = data.validation?.[key];
            const segments = buildWeightSegments(components);
            const totalWeight = segments.reduce((sum, seg) => sum + seg.weight, 0);
            const weeksLabel = horizonWeeksText(key);
            const annLabel = horizonAnnualisationText(key);

            return (
              <article key={key} className="cm-ev-committee-cell">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[var(--cm-text)] cm-tabular m-0">
                      {key} <span className="font-normal text-[var(--cm-muted)]">/ {weeksLabel}</span>
                    </h3>
                    {annLabel && (
                      <p className="text-[11px] text-[var(--cm-muted)] cm-tabular m-0">
                        Horizon risk scaling {annLabel}
                      </p>
                    )}
                  </div>
                  {typeof validation?.quality_gate_passed === 'boolean' && (
                    <span className={`cm-ev-pill ${validation.quality_gate_passed ? 'cm-ev-pill--good' : 'cm-ev-pill--bad'}`}>
                      {validation.quality_gate_passed ? 'Passed' : 'Failed'}
                    </span>
                  )}
                </div>

                {segments.length > 0 && totalWeight > 0 && (
                  <div className="space-y-2">
                    <div
                      className="cm-ev-stack-bar"
                      role="img"
                      aria-label={`${key} committee weights: ${segments
                        .map((seg) => `${seg.label} ${((seg.weight / totalWeight) * 100).toFixed(0)}%`)
                        .join(', ')}`}
                    >
                      {segments.map((seg) => (
                        <span
                          key={seg.key}
                          className={seg.className}
                          style={{ width: `${((seg.weight / totalWeight) * 100).toFixed(2)}%` }}
                          title={`${seg.label}: ${((seg.weight / totalWeight) * 100).toFixed(1)}%`}
                        />
                      ))}
                    </div>
                    <ul className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] m-0 p-0 list-none cm-tabular">
                      {segments.map((seg) => (
                        <li key={seg.key} className="flex items-center justify-between gap-2 text-[var(--cm-muted)]">
                          <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
                            <span className={`w-2 h-2 rounded-sm shrink-0 ${seg.className}`} aria-hidden="true" />
                            <span className="truncate">{seg.label}</span>
                          </span>
                          <span className="text-[var(--cm-text)] font-medium">
                            {((seg.weight / totalWeight) * 100).toFixed(0)}%
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="flex flex-wrap gap-1.5">
                  {typeof components?.cqr_applied === 'boolean' && (
                    <span className={`cm-ev-pill ${components.cqr_applied ? 'cm-ev-pill--forecast' : ''}`}>
                      CQR: {components.cqr_applied ? 'Active' : 'Raw'}
                    </span>
                  )}
                  {isFiniteNum(components?.consensus_agreement) && (
                    <span className="cm-ev-pill cm-tabular">
                      Consensus: {fmtPct(components.consensus_agreement, 0)}
                    </span>
                  )}
                </div>

                {validation && (
                  <dl className="grid grid-cols-2 gap-x-3 gap-y-2.5 pt-3 mt-auto border-t border-[var(--cm-border-subtle)] text-[11px] cm-tabular m-0">
                    <div>
                      <dt className="text-[var(--cm-muted)]">Gate Score</dt>
                      <dd className="m-0 font-medium text-[var(--cm-text)]">
                        {isFiniteNum(validation.quality_gate_score) ? fmtNum(validation.quality_gate_score, 2) : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[var(--cm-muted)]">NoOv DA</dt>
                      <dd className="m-0 font-medium text-[var(--cm-text)]">{fmtPct(validation.non_overlapping_da, 1)}</dd>
                    </div>
                    <div>
                      <dt className="text-[var(--cm-muted)]">NoOv Sharpe</dt>
                      <dd className="m-0 font-medium text-[var(--cm-text)]">{fmtNum(validation.non_overlapping_sharpe, 2)}</dd>
                    </div>
                    <div>
                      <dt className="text-[var(--cm-muted)]">PI80</dt>
                      <dd className="m-0 font-medium text-[var(--cm-text)]">{fmtPct(validation.pi80_coverage, 1)}</dd>
                    </div>
                  </dl>
                )}
              </article>
            );
          })}
        </div>

        {dw && (
          <footer className="cm-ev-band-foot">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 cm-tabular">
              <span>
                Window:{' '}
                <strong className="cm-mono text-[var(--cm-text)] font-medium">
                  {fmtIsoDate(dw.start_date)} → {fmtIsoDate(dw.end_date)}
                </strong>
              </span>
              <span>
                Weekly bars: <strong className="text-[var(--cm-text)] font-medium">{fmtInt(dw.weekly_bars)}</strong>
              </span>
              <span>
                Coverage:{' '}
                <strong className="text-[var(--cm-text)] font-medium">
                  {isFiniteNum(dw.years_covered) ? `${dw.years_covered.toFixed(1)} yrs` : '—'}
                </strong>
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {feedFlag('FRED Macro', dw.fred_macro_enabled)}
              {feedFlag('LME Physical', dw.physical_data_enabled)}
              {feedFlag('CFTC COT', dw.cot_positioning_enabled)}
            </div>
          </footer>
        )}
      </div>
    </section>
  );
}
