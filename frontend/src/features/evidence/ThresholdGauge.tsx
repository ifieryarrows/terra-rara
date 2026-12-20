import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeGaugeStatus } from '../../i18n/domain';
import { clamp01, isFiniteNum } from './evidence-format';

export type GaugeStatus = 'PASS' | 'WARN' | 'FAIL' | 'DIAG' | 'N/A';

export interface ThresholdGaugeProps {
  value?: number | null;
  domain: readonly [number, number];
  /** Lower bound of passing band (inclusive). */
  min?: number;
  /** Upper bound of passing band (inclusive). */
  max?: number;
  /** Optional hairline target tick (e.g., 80% target inside PI80 band, or parity 1.00). */
  tick?: number;
  status: GaugeStatus;
  lowLabel?: string;
  highLabel?: string;
  ariaLabel: string;
}

const statusToFillClass: Record<GaugeStatus, string> = {
  PASS: 'cm-ev-gauge__fill--pass',
  WARN: 'cm-ev-gauge__fill--warn',
  FAIL: 'cm-ev-gauge__fill--fail',
  DIAG: 'cm-ev-gauge__fill--diag',
  'N/A': '',
};

const statusToPillClass: Record<GaugeStatus, string> = {
  PASS: 'cm-ev-pill--good',
  WARN: 'cm-ev-pill--warn',
  FAIL: 'cm-ev-pill--bad',
  DIAG: 'cm-ev-pill--forecast',
  'N/A': '',
};

/**
 * OpenBB-style horizontal bullet gauge. Uses transform: scaleX() exclusively
 * for the active bar fill so updates stay compositor-only.
 */
export function ThresholdGauge({
  value,
  domain,
  min,
  max,
  tick,
  status,
  lowLabel,
  highLabel,
  ariaLabel,
}: ThresholdGaugeProps) {
  const { readyLocale } = usePreferences();
  const [lo, hi] = domain;
  const span = hi - lo > 0 ? hi - lo : 1;
  const toPct = (v: number) => clamp01((v - lo) / span);

  const hasValue = isFiniteNum(value);
  const fillScale = hasValue ? toPct(value) : 0;

  const bandStart = isFiniteNum(min) ? toPct(min) : 0;
  const bandEnd = isFiniteNum(max) ? toPct(max) : 1;
  const showBand = isFiniteNum(min) || isFiniteNum(max);

  const tickPos = isFiniteNum(tick)
    ? toPct(tick)
    : isFiniteNum(min)
      ? toPct(min)
      : isFiniteNum(max)
        ? toPct(max)
        : null;

  return (
    <div className="cm-ev-gauge" role="img" aria-label={ariaLabel}>
      <div className="cm-ev-gauge__track" aria-hidden="true">
        {showBand && bandEnd > bandStart && (
          <div
            className="cm-ev-gauge__band"
            style={{
              left: `${(bandStart * 100).toFixed(2)}%`,
              width: `${((bandEnd - bandStart) * 100).toFixed(2)}%`,
            }}
          />
        )}
        {hasValue && (
          <div
            className={`cm-ev-gauge__fill ${statusToFillClass[status]}`}
            style={{ transform: `scaleX(${fillScale.toFixed(4)})` }}
          />
        )}
        {tickPos !== null && (
          <div
            className="cm-ev-gauge__tick"
            style={{ left: `${(tickPos * 100).toFixed(2)}%` }}
          />
        )}
      </div>
      <div className="cm-ev-gauge__meta">
        <span className="cm-tabular">{lowLabel ?? ''}</span>
        <span className={`cm-ev-pill ${statusToPillClass[status]}`}>{localizeGaugeStatus(status, readyLocale)}</span>
        <span className="cm-tabular">{highLabel ?? ''}</span>
      </div>
    </div>
  );
}

export interface SignBalanceGaugeProps {
  predPosRate?: number | null;
  actualPosRate?: number | null;
  collapsed: boolean;
}

/** Dual bar comparing predicted vs. actual positive-week rates with [8%, 92%] collapse guards. */
export function SignBalanceGauge({ predPosRate, actualPosRate, collapsed }: SignBalanceGaugeProps) {
  const { readyLocale, t, fmt } = usePreferences();
  const status: GaugeStatus =
    !isFiniteNum(predPosRate) && !isFiniteNum(actualPosRate)
      ? 'N/A'
      : collapsed
        ? 'FAIL'
        : 'PASS';

  return (
    <div
      className="cm-ev-gauge"
      role="img"
      aria-label={t('models.signBalanceAria', { status: localizeGaugeStatus(status, readyLocale) })}
    >
      <div className="cm-ev-gauge__track" aria-hidden="true">
        <div
          className="cm-ev-gauge__band"
          style={{ left: '8%', width: '84%' }}
        />
        {isFiniteNum(predPosRate) && (
          <div
            className={`cm-ev-gauge__fill ${collapsed ? 'cm-ev-gauge__fill--fail' : 'cm-ev-gauge__fill--diag'}`}
            style={{ transform: `scaleX(${clamp01(predPosRate).toFixed(4)})` }}
          />
        )}
        {isFiniteNum(actualPosRate) && (
          <div
            className="cm-ev-gauge__tick"
            style={{ left: `${(clamp01(actualPosRate) * 100).toFixed(2)}%` }}
          />
        )}
      </div>
      <div className="cm-ev-gauge__meta">
        <span className="cm-tabular">{fmt.pct(0.08, 0)}</span>
        <span className={`cm-ev-pill ${statusToPillClass[status]}`}>{localizeGaugeStatus(status, readyLocale)}</span>
        <span className="cm-tabular">{fmt.pct(0.92, 0)}</span>
      </div>
    </div>
  );
}
