import { useId } from 'react';
import { Link } from 'react-router-dom';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeGateNote } from '../../i18n/domain';
import type { QualityGateResponse, TFTMetrics } from '../../types';
import { finite } from './chart-data';

export interface QualityGateThresholds {
  sampleCount: number;
  nEff: number;
  minWeeklyDa: number;
  minWeeklySharpe: number;
  minWeeklyMagnitudeRatio: number;
  maxWeeklyMagnitudeRatio: number;
  maxWeeklyRawMagnitudeRatio: number;
  maxWeeklyMaeVsNaiveZero: number;
  pi80Low: number;
  pi80High: number;
  maxPi80WidthRatio: number;
  minPi96Cov: number;
  maxPi96WidthRatio: number;
  maxCrossingRate: number;
}

/**
 * Mirror `backend/app/quality_gate.py` threshold derivations so UI badges and
 * gauges never contradict backend promotion decisions.
 */
export function computeQualityGateThresholds(sampleCount?: number | null): QualityGateThresholds {
  const n = typeof sampleCount === 'number' && Number.isFinite(sampleCount) && sampleCount > 0
    ? Math.trunc(sampleCount)
    : 0;
  const minWeeklyDa = n === 0 || n >= 300 ? 0.49 : n >= 150 ? 0.47 : 0.45;
  const nEff = Math.max((n > 0 ? n : 100) / 5, 1);
  const pi80Tol = Math.max(0.08, Math.min(0.18, 1.65 * Math.sqrt((0.8 * 0.2) / Math.max(nEff, 10))));
  const pi80Low = Math.round((0.8 - pi80Tol) * 10000) / 10000;
  const pi80High = Math.round(Math.min(0.98, 0.8 + pi80Tol) * 10000) / 10000;
  const minPi96Cov = nEff < 25 ? 0.85 : 0.88;

  return {
    sampleCount: n,
    nEff,
    minWeeklyDa,
    minWeeklySharpe: -0.35,
    minWeeklyMagnitudeRatio: 0.02,
    maxWeeklyMagnitudeRatio: 2.5,
    maxWeeklyRawMagnitudeRatio: 3.0,
    maxWeeklyMaeVsNaiveZero: 1.12,
    pi80Low,
    pi80High,
    maxPi80WidthRatio: 2.2,
    minPi96Cov,
    maxPi96WidthRatio: 3.2,
    maxCrossingRate: 0.001,
  };
}

export function hasWeeklySignCollapse(predPosRate?: number, actualPosRate?: number): boolean {
  if (!finite(predPosRate) || !finite(actualPosRate)) return false;
  return (predPosRate > 0.92 && actualPosRate < 0.67) || (predPosRate < 0.08 && actualPosRate > 0.33);
}

export function evaluateClientQualityGate(
  metrics?: TFTMetrics | null,
  qualityGate?: QualityGateResponse | null,
): {
  thresholds: QualityGateThresholds;
  passed: boolean | null;
  partial: boolean;
  reasons: string[];
  warnings: string[];
} {
  const m = metrics ?? {};
  const thresholds = computeQualityGateThresholds(m.weekly_sample_count);

  if (qualityGate) {
    return {
      thresholds,
      passed: qualityGate.passed,
      partial: false,
      reasons: qualityGate.reasons ?? [],
      warnings: qualityGate.warnings ?? [],
    };
  }

  const weeklyDa = m.weekly_directional_accuracy;
  const effectiveWeeklySharpe = finite(m.weekly_sharpe_ratio_hac)
    ? m.weekly_sharpe_ratio_hac
    : m.weekly_sharpe_ratio;

  const breachChecks: boolean[] = [
    finite(weeklyDa) ? weeklyDa >= thresholds.minWeeklyDa : true,
    finite(effectiveWeeklySharpe) ? effectiveWeeklySharpe >= thresholds.minWeeklySharpe : true,
    finite(m.weekly_magnitude_ratio)
      ? m.weekly_magnitude_ratio >= thresholds.minWeeklyMagnitudeRatio &&
        m.weekly_magnitude_ratio <= thresholds.maxWeeklyMagnitudeRatio
      : true,
    finite(m.weekly_raw_magnitude_ratio)
      ? m.weekly_raw_magnitude_ratio <= thresholds.maxWeeklyRawMagnitudeRatio
      : true,
    finite(m.weekly_mae_vs_naive_zero)
      ? m.weekly_mae_vs_naive_zero <= thresholds.maxWeeklyMaeVsNaiveZero
      : true,
    !hasWeeklySignCollapse(m.weekly_pred_positive_rate, m.weekly_actual_positive_rate),
    finite(m.weekly_pi80_coverage)
      ? m.weekly_pi80_coverage >= thresholds.pi80Low && m.weekly_pi80_coverage <= thresholds.pi80High
      : true,
    finite(m.weekly_pi80_width_ratio)
      ? m.weekly_pi80_width_ratio <= thresholds.maxPi80WidthRatio
      : true,
    finite(m.weekly_pi96_coverage) ? m.weekly_pi96_coverage >= thresholds.minPi96Cov : true,
    finite(m.weekly_pi96_width_ratio)
      ? m.weekly_pi96_width_ratio <= thresholds.maxPi96WidthRatio
      : true,
    ...[
      m.weekly_quantile_crossing_rate,
      m.weekly_sorted_quantile_crossing_rate,
      m.weekly_ordered_quantile_crossing_rate,
      m.weekly_median_sort_gap_max,
      m.quantile_crossing_rate,
      m.median_sort_gap_max,
    ].map((v) => (finite(v) ? v <= thresholds.maxCrossingRate : true)),
  ];

  const anyBreach = breachChecks.some((ok) => !ok);
  const weeklyPassed = finite(weeklyDa) && weeklyDa >= thresholds.minWeeklyDa;
  const hasSummaryTelemetry =
    finite(weeklyDa) &&
    (finite(effectiveWeeklySharpe) || finite(m.weekly_pi80_coverage) || finite(m.sharpe_ratio));

  const warnings: string[] = [];
  if (finite(m.sharpe_ratio) && m.sharpe_ratio < -0.3) {
    warnings.push(`T+1 diagnostic Sharpe ${m.sharpe_ratio.toFixed(2)} < -0.30`);
  }
  if (finite(m.weekly_tail_capture_rate) && m.weekly_tail_capture_rate < 0.3) {
    warnings.push(`Weekly tail capture ${(m.weekly_tail_capture_rate * 100).toFixed(0)}% < 30%`);
  }

  return {
    thresholds,
    passed: anyBreach ? false : hasSummaryTelemetry || weeklyPassed ? true : null,
    partial: !anyBreach && !hasSummaryTelemetry && weeklyPassed,
    reasons: [],
    warnings,
  };
}

function polarToXY(cx: number, cy: number, radius: number, angleDeg: number) {
  const rad = (angleDeg * Math.PI) / 180;
  return {
    x: cx + radius * Math.cos(rad),
    y: cy + radius * Math.sin(rad),
  };
}

function describeArc(cx: number, cy: number, radius: number, startDeg: number, endDeg: number): string {
  const start = polarToXY(cx, cy, radius, startDeg);
  const end = polarToXY(cx, cy, radius, endDeg);
  const largeArc = endDeg - startDeg > 180 ? 1 : 0;
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${radius} ${radius} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function ModelReliability({
  metrics,
  qualityGate,
  unavailable,
}: {
  metrics?: TFTMetrics | null;
  qualityGate?: QualityGateResponse | null;
  unavailable: boolean;
}) {
  const { readyLocale, t, fmt } = usePreferences();
  const uid = useId().replace(/:/g, '');
  const m: TFTMetrics = metrics ?? {};
  const evaluation = evaluateClientQualityGate(m, qualityGate);
  const { thresholds } = evaluation;

  const weekly = m.weekly_directional_accuracy;
  const dailySharpe = m.sharpe_ratio;
  const hasHacSharpe = finite(m.weekly_sharpe_ratio_hac);
  const weeklySharpe = hasHacSharpe ? m.weekly_sharpe_ratio_hac : m.weekly_sharpe_ratio;
  const weeklyMaeRatio = m.weekly_mae_vs_naive_zero;
  const predPosRate = m.weekly_pred_positive_rate;
  const actualPosRate = m.weekly_actual_positive_rate;
  const signCollapsed = hasWeeklySignCollapse(predPosRate, actualPosRate);
  const pi80 = m.weekly_pi80_coverage;
  const varianceRatio = m.variance_ratio;
  const predStd = m.pred_std;
  const actualStd = m.actual_std;
  const threshold = thresholds.minWeeklyDa;

  const weeklyKnown = finite(weekly);
  const weeklyPassed = weeklyKnown && weekly >= threshold;

  let gateLabel = t('ticket.gateUnavailable');
  let gateToneClass = 'text-[var(--cm-muted)]';
  let gateDotClass = 'bg-slate-500';
  if (!unavailable && (metrics || qualityGate)) {
    if (evaluation.passed === false) {
      gateLabel = t('ticket.gateBreach');
      gateToneClass = 'cm-tone-bad';
      gateDotClass = 'bg-rose-400';
    } else if (evaluation.passed === true && !evaluation.partial) {
      gateLabel = t('ticket.gatePassed');
      gateToneClass = 'cm-tone-good';
      gateDotClass = 'bg-emerald-400 shadow-[0_0_8px_rgba(106,217,174,0.75)]';
    } else if (evaluation.passed === true && evaluation.partial) {
      gateLabel = t('ticket.gatePartial');
      gateToneClass = 'cm-tone-copper';
      gateDotClass = 'bg-[#e6a47a]';
    } else {
      gateLabel = t('ticket.gatePending');
    }
  }

  // Orbital gauge geometry: 250deg arc from 145deg to 395deg
  const cx = 95;
  const cy = 78;
  const radius = 60;
  const startDeg = 145;
  const sweepDeg = 250;
  const endDeg = startDeg + sweepDeg;

  const trackPath = describeArc(cx, cy, radius, startDeg, endDeg);
  const outerHaloPath = describeArc(cx, cy, radius + 9, startDeg + 8, endDeg - 8);
  const progressRatio = weeklyKnown ? clamp01(weekly) : 0;
  const activeEndDeg = startDeg + progressRatio * sweepDeg;
  const activePath = progressRatio > 0.01 ? describeArc(cx, cy, radius, startDeg, activeEndDeg) : '';
  const tipPos = polarToXY(cx, cy, radius, activeEndDeg);

  const threshDeg = startDeg + threshold * sweepDeg;
  const threshInner = polarToXY(cx, cy, radius - 6, threshDeg);
  const threshOuter = polarToXY(cx, cy, radius + 6, threshDeg);

  const fiftyDeg = startDeg + 0.5 * sweepDeg;
  const fiftyInner = polarToXY(cx, cy, radius - 4, fiftyDeg);
  const fiftyOuter = polarToXY(cx, cy, radius + 4, fiftyDeg);

  const arcStroke = !weeklyKnown
    ? 'rgba(163, 175, 191, 0.35)'
    : weeklyPassed
      ? `url(#${uid}-arc-good)`
      : `url(#${uid}-arc-bad)`;

  const dispersionRatio = finite(varianceRatio)
    ? varianceRatio
    : (finite(predStd) && finite(actualStd) && actualStd > 0 ? predStd / actualStd : null);

  const dailySharpeRatio01 = finite(dailySharpe) ? clamp01((dailySharpe + 1) / 3) : null;
  const weeklySharpeRatio01 = finite(weeklySharpe) ? clamp01((weeklySharpe + 1) / 3) : null;
  const pi80InGate = finite(pi80) && pi80 >= thresholds.pi80Low && pi80 <= thresholds.pi80High;
  const pi80LowPct = fmt.int(Math.round(thresholds.pi80Low * 100));
  const pi80HighPct = fmt.int(Math.round(thresholds.pi80High * 100));

  return (
    <div className="cm-reliability space-y-3">
      {/* Top status line */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--cm-border)] pb-2.5 text-xs">
        <span className="inline-flex items-center gap-2 font-medium tracking-wide">
          <span className={`h-2 w-2 rounded-full ${gateDotClass}`} aria-hidden="true" />
          <span className={gateToneClass}>{gateLabel}</span>
        </span>
      </div>

      {/* Orbital Arc Gauge for Primary 5D Directional Accuracy */}
      <div className="flex flex-col items-center pt-1 pb-1.5">
        <div className="relative w-full max-w-[13.5rem]">
          <svg viewBox="0 0 190 124" className="block h-auto w-full overflow-visible" aria-hidden="true">
            <defs>
              <linearGradient id={`${uid}-arc-good`} x1="0%" y1="100%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#dda174" />
                <stop offset="100%" stopColor="#74c7a9" />
              </linearGradient>
              <linearGradient id={`${uid}-arc-bad`} x1="0%" y1="100%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#dda174" />
                <stop offset="100%" stopColor="#db8296" />
              </linearGradient>
            </defs>

            <path d={outerHaloPath} fill="none" stroke="rgba(221, 161, 116, 0.14)" strokeWidth="1" strokeDasharray="2 5" />
            <path d={trackPath} fill="none" stroke="rgba(163, 175, 191, 0.14)" strokeWidth="6.5" strokeLinecap="round" />

            <line
              x1={fiftyInner.x}
              y1={fiftyInner.y}
              x2={fiftyOuter.x}
              y2={fiftyOuter.y}
              stroke="rgba(163, 175, 191, 0.35)"
              strokeWidth="1.25"
            />

            {activePath && (
              <path d={activePath} fill="none" stroke={arcStroke} strokeWidth="6.5" strokeLinecap="round" />
            )}

            <line
              x1={threshInner.x}
              y1={threshInner.y}
              x2={threshOuter.x}
              y2={threshOuter.y}
              stroke="#dda174"
              strokeWidth="2"
              strokeLinecap="round"
            />

            {weeklyKnown && progressRatio > 0.01 && (
              <g>
                <circle cx={tipPos.x} cy={tipPos.y} r="5.5" fill={weeklyPassed ? 'rgba(116, 199, 169, 0.25)' : 'rgba(219, 130, 150, 0.25)'} />
                <circle cx={tipPos.x} cy={tipPos.y} r="3" fill={weeklyPassed ? '#74c7a9' : '#db8296'} stroke="var(--cm-bg)" strokeWidth="1.2" />
              </g>
            )}
          </svg>

          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pt-3 text-center">
            <span className="text-[10px] font-semibold tracking-[0.2em] text-[var(--cm-muted)] uppercase">
              {t('reliability.5dAccuracy')}
            </span>
            <strong
              className={`mt-0.5 text-[1.65rem] leading-none font-medium tracking-tight tabular-nums ${
                !weeklyKnown ? 'text-[var(--cm-muted)]' : weeklyPassed ? 'cm-tone-good' : 'cm-tone-bad'
              }`}
            >
              {weeklyKnown ? fmt.pct(weekly, 1) : '—'}
            </strong>
          </div>
        </div>

        <div className="mt-1 flex flex-col items-center text-center">
          <span className="text-xs font-medium text-[var(--cm-text)]">{t('reliability.5dDa')}</span>
          <span className="mt-0.5 text-[11px] text-[var(--cm-muted)]">
            {t('reliability.passMin', { pct: fmt.int(Math.round(threshold * 100)) })}
          </span>
        </div>
        {!weeklyKnown && <p className="cm-chart-note">{t('reliability.weeklyUnavailable')}</p>}
      </div>

      {/* Primary metrics visible upfront */}
      <div className="divide-y divide-[var(--cm-border)]">
        {finite(weeklySharpe) && (
          <div className="cm-reliability-row">
            <div className="min-w-0 flex-1">
              <span>{t('reliability.5dSharpe')}</span>
              <small>{t('reliability.sharpeHint', { min: fmt.num(thresholds.minWeeklySharpe, 2) })}</small>
              {weeklySharpeRatio01 !== null && (
                <div className="mt-1.5 h-1 w-full max-w-[11rem] overflow-hidden rounded-full bg-[var(--cm-border)]" aria-hidden="true">
                  <div
                    className={`h-full w-full origin-left rounded-full ${
                      weeklySharpe >= 0
                        ? 'bg-[#74c7a9]/75'
                        : weeklySharpe >= thresholds.minWeeklySharpe
                          ? 'bg-[#dda174]/80'
                          : 'bg-[#db8296]/75'
                    }`}
                    style={{ transform: `scaleX(${Math.max(0.08, weeklySharpeRatio01)})` }}
                  />
                </div>
              )}
            </div>
            <strong
              className={
                weeklySharpe >= 0
                  ? 'cm-tone-good'
                  : weeklySharpe >= thresholds.minWeeklySharpe
                    ? 'text-[var(--cm-text)]'
                    : 'cm-tone-bad'
              }
            >
              {fmt.num(weeklySharpe, 2)}
            </strong>
          </div>
        )}

        <div className="cm-reliability-row">
          <div className="min-w-0 flex-1">
            <span>{t('reliability.pi80Rate')}</span>
            <small>
              {finite(pi80)
                ? t('reliability.targetBand', { lo: pi80LowPct, hi: pi80HighPct })
                : t('reliability.intervalCalib')}
            </small>
            {finite(pi80) && (
              <div className="relative mt-1.5 h-1 w-full max-w-[11rem] overflow-hidden rounded-full bg-[var(--cm-border)]" aria-hidden="true">
                <div
                  className="absolute inset-y-0 bg-[#74c7a9]/25"
                  style={{
                    left: `${(thresholds.pi80Low * 100).toFixed(1)}%`,
                    width: `${((thresholds.pi80High - thresholds.pi80Low) * 100).toFixed(1)}%`,
                  }}
                />
                <div
                  className={`h-full w-full origin-left rounded-full ${pi80InGate ? 'bg-[#74c7a9]/80' : 'bg-[#db8296]/80'}`}
                  style={{ transform: `scaleX(${clamp01(pi80)})` }}
                />
              </div>
            )}
          </div>
          <strong
            className={
              finite(pi80)
                ? pi80InGate
                  ? 'cm-tone-good'
                  : 'cm-tone-bad'
                : 'text-[var(--cm-muted)]'
            }
          >
            {finite(pi80)
              ? fmt.pct(pi80, 0)
              : finite(dispersionRatio)
                ? `VR ${fmt.num(dispersionRatio, 2)}`
                : '—'}
          </strong>
        </div>
      </div>

      {/* Technical researcher diagnostics tucked cleanly into native disclosure */}
      <details className="cm-chart-table">
        <summary>{t('reliability.techDetails')}</summary>
        <div className="mt-2 divide-y divide-[var(--cm-border)]">
          {finite(weeklyMaeRatio) && (
            <div className="cm-reliability-row">
              <div className="min-w-0 flex-1">
                <span>{t('reliability.weeklyMaeNaive')}</span>
                <small>{t('reliability.max', { max: fmt.num(thresholds.maxWeeklyMaeVsNaiveZero, 2) })}</small>
              </div>
              <strong
                className={
                  weeklyMaeRatio <= 1.0
                    ? 'cm-tone-good'
                    : weeklyMaeRatio <= thresholds.maxWeeklyMaeVsNaiveZero
                      ? 'text-[var(--cm-text)]'
                      : 'cm-tone-bad'
                }
              >
                {fmt.num(weeklyMaeRatio, 3)}
              </strong>
            </div>
          )}

          {(finite(predPosRate) || finite(actualPosRate)) && (
            <div className="cm-reliability-row">
              <div className="min-w-0 flex-1">
                <span>{t('reliability.signalBalance')}</span>
                <small>{t('reliability.signalBalanceHint')}</small>
              </div>
              <strong className={signCollapsed ? 'cm-tone-bad' : 'text-[var(--cm-text)]'}>
                {finite(predPosRate) ? fmt.pct(predPosRate, 0) : '—'} /{' '}
                {finite(actualPosRate) ? fmt.pct(actualPosRate, 0) : '—'}
              </strong>
            </div>
          )}

          {finite(dispersionRatio) && (
            <div className="cm-reliability-row">
              <div className="min-w-0 flex-1">
                <span>{t('reliability.varianceRatio')}</span>
                <small>{t('reliability.varianceRatioHint')}</small>
              </div>
              <strong className="text-[var(--cm-text)]">VR {fmt.num(dispersionRatio, 2)}</strong>
            </div>
          )}

          <div className="cm-reliability-row">
            <div className="min-w-0 flex-1">
              <span>{t('reliability.dailySharpe')}</span>
              <small>{t('reliability.dailySharpeHint')}</small>
              {dailySharpeRatio01 !== null && (
                <div className="mt-1.5 h-1 w-full max-w-[11rem] overflow-hidden rounded-full bg-[var(--cm-border)]" aria-hidden="true">
                  <div
                    className={`h-full w-full origin-left rounded-full ${
                      dailySharpe! >= 0 ? 'bg-[#8eadde]/85' : dailySharpe! >= -0.3 ? 'bg-[#dda174]/80' : 'bg-[#db8296]/75'
                    }`}
                    style={{ transform: `scaleX(${Math.max(0.08, dailySharpeRatio01)})` }}
                  />
                </div>
              )}
            </div>
            <strong
              className={
                !finite(dailySharpe)
                  ? 'text-[var(--cm-muted)]'
                  : dailySharpe >= 0
                    ? 'cm-tone-good'
                    : dailySharpe < -0.3
                      ? 'cm-tone-copper'
                      : 'text-[var(--cm-text)]'
              }
            >
              {finite(dailySharpe) ? fmt.num(dailySharpe, 2) : '—'}
            </strong>
          </div>
        </div>
      </details>

      {evaluation.passed === false && evaluation.reasons.length > 0 && (
        <p className="cm-chart-note cm-tone-bad">
          {localizeGateNote(evaluation.reasons[0], readyLocale)}
          {evaluation.reasons.length > 1 ? t('reliability.moreReasons', { count: evaluation.reasons.length - 1 }) : ''}
        </p>
      )}
      {evaluation.passed === true && evaluation.warnings.length > 0 && (
        <p className="cm-chart-note cm-tone-copper">
          {t(fmt.plural(evaluation.warnings.length, { one: 'reliability.diagNoteOne', other: 'reliability.diagNoteOther' }) as 'reliability.diagNoteOne' | 'reliability.diagNoteOther', { count: evaluation.warnings.length })}
        </p>
      )}
      {unavailable && <p className="cm-chart-note">{t('reliability.metricsErr')}</p>}
      <Link className="cm-text-link" to="/models">{t('ticket.fullModelReport')}</Link>
    </div>
  );
}
