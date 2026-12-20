import { memo } from 'react';
import clsx from 'clsx';
import { usePreferences } from '../../contexts/PreferencesContext';
import type { Tactical5DScenarioBlock } from '../../types';

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function formatSignedPct(value: number | null | undefined, digits = 2): string {
  if (!finite(value)) return '—';
  const pct = value * 100;
  return `${pct >= 0 ? '+' : ''}${pct.toFixed(digits)}%`;
}

function formatUsd(value: number | null | undefined): string {
  if (!finite(value)) return '—';
  return `$${value.toFixed(2)}`;
}

export interface Tactical5DScenarioCardProps {
  tactical5d: Tactical5DScenarioBlock;
  coneSkewRatio?: number | null;
  t1Impulse?: string | null;
  t1Return?: number | null;
}

export const Tactical5DScenarioCard = memo(function Tactical5DScenarioCard({
  tactical5d,
}: Tactical5DScenarioCardProps) {
  const { t } = usePreferences();
  const stance = tactical5d.stance?.toUpperCase() ?? 'RANGE_BOUND';
  const stanceLabel = stance === 'BULLISH'
    ? t('ticket.bullish')
    : stance === 'BEARISH'
      ? t('ticket.bearish')
      : t('ticket.rangeBound');
  const stanceClass =
    stance === 'BULLISH'
      ? 'cm-tactical-stance--bull'
      : stance === 'BEARISH'
        ? 'cm-tactical-stance--bear'
        : 'cm-tactical-stance--range';

  const rawBull = finite(tactical5d.prob_bull) ? Math.max(0, tactical5d.prob_bull) : null;
  const rawFlat = finite(tactical5d.prob_range) ? Math.max(0, tactical5d.prob_range) : null;
  const rawBear = finite(tactical5d.prob_bear) ? Math.max(0, tactical5d.prob_bear) : null;
  const total = (rawBull ?? 0) + (rawFlat ?? 0) + (rawBear ?? 0);
  const bullPct = total > 0 && rawBull != null ? (rawBull / total) * 100 : 33.4;
  const flatPct = total > 0 && rawFlat != null ? (rawFlat / total) * 100 : 33.3;
  const bearPct = total > 0 && rawBear != null ? (rawBear / total) * 100 : 33.3;

  const hasActiveTarget = Boolean(tactical5d.signal_active && finite(tactical5d.primary_scenario_return));
  const targetLabel = hasActiveTarget ? t('ticket.target') : t('ticket.typicalSwing');
  const targetValue = hasActiveTarget
    ? `${formatSignedPct(tactical5d.primary_scenario_return)}${finite(tactical5d.primary_scenario_price) ? ` (${formatUsd(tactical5d.primary_scenario_price)})` : ''}`
    : finite(tactical5d.mae_5d_return) || finite(tactical5d.mfe_5d_return)
      ? `${formatSignedPct(tactical5d.mae_5d_return ?? null)} – ${formatSignedPct(tactical5d.mfe_5d_return ?? null)}`
      : '—';

  const stopLabel = finite(tactical5d.invalidation_return) ? t('ticket.invalidation') : t('ticket.excursionBand');
  const stopValue = finite(tactical5d.invalidation_return)
    ? `${formatSignedPct(tactical5d.invalidation_return)}${finite(tactical5d.invalidation_price) ? ` (${formatUsd(tactical5d.invalidation_price)})` : ''}`
    : finite(tactical5d.mae_5d_price) && finite(tactical5d.mfe_5d_price)
      ? `${formatUsd(tactical5d.mae_5d_price)} – ${formatUsd(tactical5d.mfe_5d_price)}`
      : '—';

  const ratioLabel = finite(tactical5d.risk_reward_ratio) ? t('ticket.riskReward') : t('ticket.upDown');
  const ratioValue = finite(tactical5d.risk_reward_ratio)
    ? `${tactical5d.risk_reward_ratio.toFixed(2)}×`
    : finite(tactical5d.excursion_asymmetry)
      ? `${tactical5d.excursion_asymmetry.toFixed(2)}×`
      : '—';

  return (
    <div data-testid="tactical-5d-scenario-readout" className="cm-tactical-section">
      <div className="cm-tactical-head">
        <div className="cm-tactical-title-group">
          <span>
            {t('ticket.scenarios')}:{' '}
            <strong className={clsx('cm-tactical-stance', stanceClass)}>{stanceLabel}</strong>
          </span>
          {tactical5d.signal_active && (
            <span className="cm-tactical-active-pill">{t('ticket.activeSetup')}</span>
          )}
        </div>
        <span className="cm-tactical-probs cm-tabular">
          {`${t('ticket.bull')} ${rawBull != null ? Math.round(rawBull * 100) : '—'}% · ${t('ticket.flat')} ${rawFlat != null ? Math.round(rawFlat * 100) : '—'}% · ${t('ticket.bear')} ${rawBear != null ? Math.round(rawBear * 100) : '—'}%`}
        </span>
      </div>

      {/* Polymarket-style 3-way thick probability bar */}
      <div
        className="cm-tactical-prob-bar"
        role="img"
        aria-label={`5-day probabilities: Bull ${rawBull != null ? Math.round(rawBull * 100) : 'unavailable'}%, Flat ${rawFlat != null ? Math.round(rawFlat * 100) : 'unavailable'}%, Bear ${rawBear != null ? Math.round(rawBear * 100) : 'unavailable'}%`}
      >
        <span
          className="cm-tactical-prob-seg cm-tactical-prob-seg--bull"
          style={{ flexGrow: Math.max(0.01, bullPct) }}
        />
        <span
          className="cm-tactical-prob-seg cm-tactical-prob-seg--flat"
          style={{ flexGrow: Math.max(0.01, flatPct) }}
        />
        <span
          className="cm-tactical-prob-seg cm-tactical-prob-seg--bear"
          style={{ flexGrow: Math.max(0.01, bearPct) }}
        />
      </div>

      {/* Single clean 3-column payoff summary row */}
      <div className="cm-tactical-summary-row">
        <div className="cm-tactical-summary-cell">
          <small>{targetLabel}</small>
          <strong className={clsx('cm-tabular', hasActiveTarget && (stance === 'BEARISH' ? 'cm-tone-bad' : 'cm-tone-good'))}>
            {targetValue}
          </strong>
        </div>
        <div className="cm-tactical-summary-cell">
          <small>{stopLabel}</small>
          <strong className="cm-tabular">{stopValue}</strong>
        </div>
        <div className="cm-tactical-summary-cell cm-tactical-summary-cell--right">
          <small>{ratioLabel}</small>
          <strong className="cm-tabular">{ratioValue}</strong>
        </div>
      </div>
    </div>
  );
});
