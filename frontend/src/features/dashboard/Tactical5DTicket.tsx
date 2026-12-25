import { memo, useMemo } from 'react';
import { Link } from 'react-router-dom';
import clsx from 'clsx';
import { AlertTriangle, ShieldCheck } from 'lucide-react';
import { ViewState } from '../../components/ui/ViewState';
import { usePreferences } from '../../contexts/PreferencesContext';
import {
  formatCatalystExhaustion,
  formatCatalystWarning,
  localizeEventType,
  localizeRiskLevel,
  localizeStance,
} from '../../i18n/domain';
import { resolveEffective5DCorridor } from '../forecast/chart-data';
import { evaluateClientQualityGate } from '../forecast/ModelReliability';
import { Tactical5DScenarioCard } from './Tactical5DScenarioCard';
import type { CatalystRadar } from '../../api';
import type {
  QualityGateResponse,
  Tactical5DScenarioBlock,
  TFTAnalysisResponse,
  TFTMetrics,
  VolatilityStressBlock,
} from '../../types';

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export interface Tactical5DTicketProps {
  tftAnalysis: TFTAnalysisResponse | null;
  tftDegraded: boolean;
  tftDegradedMessage: string;
  tftSignalDir: 'BULLISH' | 'BEARISH' | 'NEUTRAL' | null;
  tftSignalLabel: string;
  tftBiasHeadline: string;
  tftReturn: number | null;
  tftWeeklyQ10: number | null;
  tftWeeklyQ90: number | null;
  tftQ10Price: number | null;
  tftQ90Price: number | null;
  tftReferencePrice: number | null | undefined;
  tftBaselineIsStale: boolean;
  tftStalenessDays: number;
  tftAnomaly: boolean | undefined;
  coneSkewRatio: number | null;
  coneSkewBadge: string | null;
  tftRiskPips: number;
  qMedianMarkerPct: number;
  qZeroMarkerPct: number | null;
  volStress: VolatilityStressBlock | null;
  volStressLabel: string;
  tactical5d: Tactical5DScenarioBlock | null;
  catalystRadar: CatalystRadar | null;
  loadError?: string;
  mergedTftMetrics?: TFTMetrics;
  tftQualityGate: QualityGateResponse | null;
  reliabilityUnavailable: boolean;
}

export const Tactical5DTicket = memo(function Tactical5DTicket({
  tftAnalysis,
  tftDegraded,
  tftDegradedMessage,
  tftSignalDir,
  tftBiasHeadline,
  tftReturn,
  tftWeeklyQ10,
  tftWeeklyQ90,
  tftQ10Price,
  tftQ90Price,
  tftReferencePrice,
  tftBaselineIsStale,
  tftStalenessDays,
  tftAnomaly,
  coneSkewRatio,
  coneSkewBadge,
  qMedianMarkerPct,
  qZeroMarkerPct,
  volStress,
  volStressLabel,
  tactical5d,
  catalystRadar,
  loadError,
  mergedTftMetrics,
  tftQualityGate,
  reliabilityUnavailable,
}: Tactical5DTicketProps) {
  const { readyLocale, t, fmt } = usePreferences();
  const formatSignedPct = (value: number | null | undefined, digits = 2) =>
    finite(value) ? fmt.pct(value, digits, { signed: true }) : '—';
  const m = mergedTftMetrics ?? {};
  const evaluation = evaluateClientQualityGate(m, tftQualityGate);
  const { thresholds } = evaluation;

  const weeklyDa = m.weekly_directional_accuracy;
  const hasHacSharpe = finite(m.weekly_sharpe_ratio_hac);
  const weeklySharpe = hasHacSharpe ? m.weekly_sharpe_ratio_hac : m.weekly_sharpe_ratio;
  const pi80 = m.weekly_pi80_coverage;
  const weeklyMaeRatio = m.weekly_mae_vs_naive_zero;
  const dailySharpe = m.sharpe_ratio;
  const predPosRate = m.weekly_pred_positive_rate;
  const actualPosRate = m.weekly_actual_positive_rate;
  const vr = finite(m.variance_ratio)
    ? m.variance_ratio
    : finite(m.pred_std) && finite(m.actual_std) && m.actual_std > 0
      ? m.pred_std / m.actual_std
      : null;

  let gateLabel = t('ticket.gateUnavailable');
  let gateToneClass = 'cm-tone-neutral';
  let gateDotClass = 'is-pending';
  if (!reliabilityUnavailable && (mergedTftMetrics || tftQualityGate)) {
    if (evaluation.passed === false) {
      gateLabel = t('ticket.gateBreach');
      gateToneClass = 'cm-tone-bad';
      gateDotClass = 'is-bad';
    } else if (evaluation.passed === true && !evaluation.partial) {
      gateLabel = t('ticket.gatePassed');
      gateToneClass = 'cm-tone-good';
      gateDotClass = 'is-good';
    } else if (evaluation.passed === true && evaluation.partial) {
      gateLabel = t('ticket.gatePartial');
      gateToneClass = 'cm-tone-copper';
      gateDotClass = 'is-warn';
    } else {
      gateLabel = t('ticket.gatePending');
    }
  }

  const volStressTone =
    volStress?.regime === 'HIGH_STRESS'
      ? 'cm-tone-bad'
      : volStress?.regime === 'ELEVATED'
        ? 'cm-tone-copper'
        : 'cm-tone-good';
  const t1Impulse = tftAnalysis?.t1_impulse ?? tftAnalysis?.weekly_forecast?.t1_impulse ?? null;
  const t1Return = tftAnalysis?.t1_return ?? tftAnalysis?.weekly_forecast?.t1_return ?? null;
  const corridor = useMemo(() => resolveEffective5DCorridor(tftAnalysis, tactical5d), [tftAnalysis, tactical5d]);
  const corridorActive = Boolean(corridor && (corridor.mode === 'bull_target' || corridor.mode === 'bear_target'));
  const showCorridorAsPrimary = Boolean(
    tactical5d?.enabled && corridor && finite(corridor.zone_low_price) && finite(corridor.zone_high_price),
  );

  const hasQuantBreakdown = Boolean(
    (tactical5d?.enabled && (
      finite(tactical5d.mfe_5d_return) ||
      finite(tactical5d.mae_5d_return) ||
      finite(tactical5d.conditional_bull_return) ||
      finite(tactical5d.conditional_bear_return) ||
      finite(tactical5d.expected_return_unconditional) ||
      finite(tactical5d.skew_tilt)
    )) ||
    finite(coneSkewRatio) ||
    Boolean(t1Impulse) ||
    finite(t1Return) ||
    (volStress?.enabled && (
      finite(volStress.vol_percentile) ||
      finite(volStress.shock_percentile) ||
      finite(volStress.vol_surge_prob) ||
      finite(volStress.tail_risk_score)
    )),
  );

  return (
    <aside className="cm-tactical-rail" aria-label={t('ticket.title')}>
      <section
        id="weekly-outlook"
        className={clsx(
          'cm-ticket-surface',
          tftSignalDir === 'BULLISH' ? 'cm-ticket-surface--bull' : tftSignalDir === 'BEARISH' ? 'cm-ticket-surface--bear' : '',
        )}
        aria-label={t('ticket.weeklyAria')}
        data-cm-route-reveal="surface"
      >
        <div className="cm-ticket-surface__head">
          <span className="cm-ticket-kicker">{t('ticket.title')}</span>
          <span className="cm-ticket-horizon cm-tabular">
            {tftAnalysis && !tftDegraded ? t('ticket.horizonDays') : t('ticket.pending')}
          </span>
        </div>

        {tftDegraded ? (
          <div className="cm-ticket-degraded">
            <div className="cm-ticket-degraded__head">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>{t('ticket.forecastUnavailable')}</span>
            </div>
            <p>{tftDegradedMessage}</p>
            <div className="cm-degraded-note">
              <span>{t('ticket.historicalAvail')}</span>
            </div>
          </div>
        ) : tftAnalysis?.prediction ? (
          <div className="cm-ticket-stack">
            {/* Block 1: Single crisp Verdict + Price Range + 80% Spectrum */}
            <div className="cm-ticket-headline">
              <div className="cm-ticket-bias-row cm-tabular">
                <span
                  data-testid="tft-5d-bias-headline"
                  className={clsx(
                    'cm-ticket-bias-value',
                    tftSignalDir === 'BULLISH'
                      ? 'cm-tone-good'
                      : tftSignalDir === 'BEARISH'
                        ? 'cm-tone-bad'
                        : 'cm-tone-neutral',
                  )}
                >
                  {tftBiasHeadline}
                </span>
                {tactical5d?.enabled && finite(tftReturn) && (
                  <span className="cm-ticket-median-pill cm-tabular" data-testid="tft-5d-median-drift">
                    {t('ticket.medianDrift')} {formatSignedPct(tftReturn)}
                  </span>
                )}
                {tftBaselineIsStale && (
                  <span
                    title={t('ticket.delayedTitle', { days: fmt.int(tftStalenessDays) })}
                    className="cm-stale-flag"
                  >
                    {t('ticket.delayed')} {fmt.int(tftStalenessDays)}{fmt.lower(t('chart.daySuffix'))}
                  </span>
                )}
              </div>

              <div className="cm-ticket-range-line cm-tabular">
                {showCorridorAsPrimary && corridor ? (
                  <strong className="cm-ticket-price-range">
                    {fmt.price(corridor.zone_low_price!, 2)} – {fmt.price(corridor.zone_high_price!, 2)}
                  </strong>
                ) : tftQ10Price != null && tftQ90Price != null && (
                  <strong className="cm-ticket-price-range">
                    {fmt.price(tftQ10Price, 2)} – {fmt.price(tftQ90Price, 2)}
                  </strong>
                )}
                {tftReferencePrice != null && (
                  <span className="cm-ticket-ref">{t('ticket.from')} {fmt.price(tftReferencePrice, 2)}</span>
                )}
              </div>

              {corridor && finite(corridor.zone_low_return) && finite(corridor.zone_high_return) && (
                <div
                  className={clsx(
                    'cm-corridor-strip cm-tabular',
                    corridor.mode === 'bull_target'
                      ? 'is-bull'
                      : corridor.mode === 'bear_target'
                        ? 'is-bear'
                        : 'is-hold',
                  )}
                  data-testid="tft-5d-corridor"
                >
                  <span className="cm-corridor-strip__label">
                    {corridor.mode === 'bull_target'
                      ? t('ticket.bullCorridor')
                      : corridor.mode === 'bear_target'
                        ? t('ticket.bearCorridor')
                        : t('ticket.holdCorridor')}
                  </span>
                  <strong>
                    {formatSignedPct(corridor.zone_low_return, 1)} → {formatSignedPct(corridor.zone_high_return, 1)}
                    {corridorActive && finite(corridor.invalidation_price)
                      ? ` · ${t('ticket.stop')} ${fmt.price(corridor.invalidation_price, 2)}`
                      : !corridorActive && finite(corridor.zone_low_price) && finite(corridor.zone_high_price)
                        ? ` (${fmt.price(corridor.zone_low_price, 2)}–${fmt.price(corridor.zone_high_price, 2)})`
                        : ''}
                  </strong>
                </div>
              )}

              {tftAnomaly && (
                <p className="cm-anomaly-callout">{t('ticket.anomaly')}</p>
              )}

              <div className="cm-ticket-spectrum-inline">
                <div className="cm-weekly-range-head">
                  <span>{t('ticket.range80')}</span>
                  {coneSkewBadge && (
                    <span className="cm-tabular cm-ticket-skew" data-testid="tft-5d-cone-skew">
                      {coneSkewBadge}
                    </span>
                  )}
                </div>
                <div className="cm-quantile-spectrum">
                  <div className="cm-quantile-bound">
                    <small>{t('ticket.downsideQ10')}</small>
                    <span className="cm-tabular cm-tone-bad">
                      {tftWeeklyQ10 != null ? formatSignedPct(tftWeeklyQ10) : '—'}
                    </span>
                  </div>
                  <div className="cm-quantile-bar-wrap" aria-hidden="true">
                    <div className="cm-quantile-bar-track">
                      <div className="cm-quantile-bar-fill" />
                      {qZeroMarkerPct != null && (
                        <span
                          className="cm-quantile-zero-tick"
                          style={{ left: `${qZeroMarkerPct}%` }}
                          title={t('ticket.zeroBaselineTitle')}
                        />
                      )}
                      <span
                        className="cm-quantile-median-dot"
                        style={{ left: `${qMedianMarkerPct}%` }}
                        title={tftReturn != null ? t('ticket.medianTitle', { pct: formatSignedPct(tftReturn) }) : undefined}
                      />
                    </div>
                  </div>
                  <div className="cm-quantile-bound cm-quantile-bound--high">
                    <small>{t('ticket.upsideQ90')}</small>
                    <span className="cm-tabular cm-tone-good">
                      {tftWeeklyQ90 != null ? formatSignedPct(tftWeeklyQ90) : '—'}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Block 2: Clean 5-Day Scenarios & 3-way Probability Bar */}
            {tactical5d?.enabled && (
              <div className="cm-ticket-section">
                <Tactical5DScenarioCard tactical5d={tactical5d} />
              </div>
            )}

            {/* Block 3: Concise Market Stress Line + Catalyst Alert + Collapsible Quant Breakdown */}
            <div className="cm-ticket-section cm-ticket-stress-block">
              {volStress?.enabled ? (
                <div data-testid="har-gjr-stress-readout" className="cm-stress-compact">
                  <div className="cm-stress-compact__main">
                    <span>
                      {t('header.stress')}: <strong className={volStressTone}>{volStressLabel}</strong>
                    </span>
                    <span className="cm-tabular cm-stress-compact__meta">
                      {[
                        volStress.har_vol5_pct != null ? `±${fmt.pct(volStress.har_vol5_pct, 1, { isRatio: false })} ${t('ticket.swing5d')}` : null,
                        finite(volStress.stress_ratio) ? `${fmt.mult(volStress.stress_ratio, 2)} ${t('ticket.normal')}` : null,
                        finite(volStress.risk_budget_mult) ? `${fmt.mult(volStress.risk_budget_mult, 2)} ${t('ticket.size')}` : null,
                      ].filter(Boolean).join(' · ')}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="cm-stress-compact__main">
                  <span>{t('header.stress')}: <strong>{localizeRiskLevel(tftAnalysis.risk_level, readyLocale, t)}</strong></span>
                </div>
              )}

              {catalystRadar && catalystRadar.status !== 'QUIET' && (catalystRadar.dominant_cluster || catalystRadar.cone_override_warning) && (
                <div
                  data-testid="catalyst-radar-callout"
                  className={clsx(
                    'cm-ticket-catalyst',
                    catalystRadar.cone_override_warning || catalystRadar.exhaustion_warning ? 'is-alert' : '',
                  )}
                >
                  {(catalystRadar.cone_override_warning || catalystRadar.exhaustion_warning) && (
                    <AlertTriangle size={13} className="shrink-0 mt-0.5" aria-hidden="true" />
                  )}
                  <span>
                    {(() => {
                      const localizedWarn = formatCatalystWarning(catalystRadar, readyLocale, t);
                      const localizedExh = formatCatalystExhaustion(catalystRadar, readyLocale, t);
                      const warnMatchesExhaustion = Boolean(
                        localizedWarn && localizedExh && localizedWarn === localizedExh,
                      );
                      const warnMentionsExhaustion =
                        warnMatchesExhaustion ||
                        Boolean(catalystRadar.cone_warning_message?.toLowerCase().includes('exhaustion')) ||
                        Boolean(catalystRadar.cone_warning_message?.toLowerCase().includes('crowded'));

                      if (catalystRadar.dominant_cluster) {
                        const dc = catalystRadar.dominant_cluster;
                        const dcLabel = dc.event_type ? localizeEventType(dc.event_type, readyLocale, t) : dc.label;
                        const isActiveCorroborated =
                          catalystRadar.status === 'CATALYST_ACTIVE' && Boolean(dc.corroborated);
                        const use24hSources = isActiveCorroborated && dc.article_count_24h > 0;
                        const headingLabel = isActiveCorroborated
                          ? t('ticket.activeCatalyst')
                          : catalystRadar.exhaustion_warning
                            ? t('ticket.crowdedRisk')
                            : t('ticket.newsCatalyst');
                        const countText = use24hSources
                          ? `${fmt.int(dc.distinct_sources)} ${t('ticket.sources24h')}`
                          : `${fmt.int(dc.article_count_72h)} ${t('ticket.reports72h')}`;
                        return (
                          <>
                            <strong>
                              {headingLabel} · {dcLabel}
                            </strong>{' '}
                            ({countText})
                            {localizedWarn ? ` — ${localizedWarn}` : ''}
                            {catalystRadar.exhaustion_warning && isActiveCorroborated && (
                              <>
                                {' · '}
                                <strong>{t('ticket.crowdedRisk')}</strong>
                                {localizedExh && !warnMentionsExhaustion ? ` — ${localizedExh}` : ''}
                              </>
                            )}
                          </>
                        );
                      }
                      return (
                        <>
                          <strong>
                            {catalystRadar.exhaustion_warning
                              ? t('ticket.crowdedRisk')
                              : t('ticket.narrativeAlert')}
                          </strong>
                          {localizedWarn ? ` — ${localizedWarn}` : ''}
                        </>
                      );
                    })()}
                  </span>
                </div>
              )}

              {hasQuantBreakdown && (
                <details className="cm-ticket-details">
                  <summary>{t('ticket.quantBreakdown')}</summary>
                  <dl className="cm-ticket-kv cm-ticket-kv--tight">
                    {tactical5d?.enabled && (finite(tactical5d.mfe_5d_return) || finite(tactical5d.mae_5d_return)) && (
                      <div className="cm-ticket-kv__row">
                        <dt>{t('ticket.mfeMae')}</dt>
                        <dd className="cm-tabular">
                          <span className="cm-tone-good">{formatSignedPct(tactical5d.mfe_5d_return, 1)}</span>
                          {' / '}
                          <span className="cm-tone-bad">{formatSignedPct(tactical5d.mae_5d_return, 1)}</span>
                        </dd>
                      </div>
                    )}
                    {tactical5d?.enabled && (finite(tactical5d.conditional_bull_return) || finite(tactical5d.conditional_bear_return)) && (
                      <div className="cm-ticket-kv__row">
                        <dt>{t('ticket.condBullBear')}</dt>
                        <dd className="cm-tabular">
                          <span className="cm-tone-good">{formatSignedPct(tactical5d.conditional_bull_return, 1)}</span>
                          {' / '}
                          <span className="cm-tone-bad">{formatSignedPct(tactical5d.conditional_bear_return, 1)}</span>
                        </dd>
                      </div>
                    )}
                    {tactical5d?.enabled && finite(tactical5d.expected_return_unconditional) && (
                      <div className="cm-ticket-kv__row">
                        <dt>{t('ticket.uncondEr')}</dt>
                        <dd className="cm-tabular">{formatSignedPct(tactical5d.expected_return_unconditional, 2)}</dd>
                      </div>
                    )}
                    {(finite(coneSkewRatio) || finite(tactical5d?.skew_tilt)) && (
                      <div className="cm-ticket-kv__row">
                        <dt>{t('ticket.coneSkew')}</dt>
                        <dd className="cm-tabular">
                          {finite(coneSkewRatio) ? fmt.mult(coneSkewRatio, 2) : '—'}
                          {finite(tactical5d?.skew_tilt)
                            ? t('ticket.tiltSuffix', { value: fmt.num(tactical5d!.skew_tilt!, 2, { signed: true }) })
                            : ''}
                        </dd>
                      </div>
                    )}
                    {(Boolean(t1Impulse) || finite(t1Return)) && (
                      <div className="cm-ticket-kv__row">
                        <dt>{t('ticket.t1Impulse')}</dt>
                        <dd className={clsx('cm-tabular', t1Impulse === 'BULLISH' ? 'cm-tone-good' : t1Impulse === 'BEARISH' ? 'cm-tone-bad' : 'cm-tone-neutral')}>
                          {localizeStance(t1Impulse ?? 'NEUTRAL', readyLocale, t)}
                          {finite(t1Return) ? ` ${formatSignedPct(t1Return, 2)}` : ''}
                        </dd>
                      </div>
                    )}
                  </dl>

                  {volStress?.enabled && (
                    finite(volStress.vol_percentile) ||
                    finite(volStress.shock_percentile) ||
                    finite(volStress.vol_surge_prob) ||
                    finite(volStress.tail_risk_score)
                  ) && (
                    <div className="cm-stress-gauges cm-tabular">
                      {finite(volStress.vol_percentile) && (
                        <span>
                          <small>{t('ticket.volPctile')}</small>
                          <b>{fmt.int(Math.round(volStress.vol_percentile))}</b>
                          <i><u style={{ transform: `scaleX(${Math.max(0.03, Math.min(1, volStress.vol_percentile / 100))})` }} /></i>
                        </span>
                      )}
                      {finite(volStress.shock_percentile) && (
                        <span>
                          <small>{t('ticket.shockPctile')}</small>
                          <b>{fmt.int(Math.round(volStress.shock_percentile))}</b>
                          <i><u style={{ transform: `scaleX(${Math.max(0.03, Math.min(1, volStress.shock_percentile / 100))})` }} /></i>
                        </span>
                      )}
                      {finite(volStress.vol_surge_prob) && (
                        <span>
                          <small>{t('ticket.surgeProb')}</small>
                          <b>{fmt.pct(volStress.vol_surge_prob, 0)}</b>
                          <i><u style={{ transform: `scaleX(${Math.max(0.03, Math.min(1, volStress.vol_surge_prob))})` }} /></i>
                        </span>
                      )}
                      {finite(volStress.tail_risk_score) && (
                        <span>
                          <small>{t('ticket.tailRisk')}</small>
                          <b>{fmt.int(Math.round(volStress.tail_risk_score * 100))}</b>
                          <i><u style={{ transform: `scaleX(${Math.max(0.03, Math.min(1, volStress.tail_risk_score))})` }} /></i>
                        </span>
                      )}
                    </div>
                  )}
                </details>
              )}
            </div>
          </div>
        ) : (
          <ViewState
            kind={loadError ? 'error' : 'empty'}
            title={loadError ? t('ticket.forecastLoadErr') : t('ticket.noForecast')}
            description={t('ticket.refreshHint')}
            compact
          />
        )}

        {/* Quality Gate Footer */}
        <div id="model-reliability" className="cm-ticket-health" aria-label={t('ticket.reliabilityAria')}>
          <div className="cm-ticket-health__top">
            <span className="cm-ticket-health__gate">
              <ShieldCheck size={13} className={gateToneClass} aria-hidden="true" />
              <i className={clsx('cm-health-dot', gateDotClass)} aria-hidden="true" />
              <strong className={gateToneClass}>{gateLabel}</strong>
            </span>
            <Link className="cm-ticket-health__link" to="/models">
              {t('ticket.fullModelReport')}
            </Link>
          </div>

          <div className="cm-ticket-health__stats cm-tabular">
            <span>
              <small>{readyLocale === 'tr' ? '5G DA' : '5D DA'}</small>
              <strong>{finite(weeklyDa) ? fmt.pct(weeklyDa, 1) : '—'}</strong>
            </span>
            <span>
              <small>{readyLocale === 'tr' ? '5G HAC Sharpe' : '5D HAC Sharpe'}</small>
              <strong>{finite(weeklySharpe) ? fmt.num(weeklySharpe, 2) : '—'}</strong>
            </span>
            <span>
              <small>PI80</small>
              <strong>{finite(pi80) ? fmt.pct(pi80, 0) : '—'}</strong>
            </span>
          </div>

          <details className="cm-ticket-health__details">
            <summary>{t('ticket.techDetails')}</summary>
            <dl className="cm-ticket-kv cm-ticket-kv--tight">
              <div className="cm-ticket-kv__row">
                <dt>{t('ticket.maeVsNaive')}</dt>
                <dd className="cm-tabular">{finite(weeklyMaeRatio) ? `${fmt.num(weeklyMaeRatio, 3)} / ${fmt.num(thresholds.maxWeeklyMaeVsNaiveZero, 2)}` : '—'}</dd>
              </div>
              <div className="cm-ticket-kv__row">
                <dt>{t('ticket.signalBalance')}</dt>
                <dd className="cm-tabular">
                  {finite(predPosRate) ? fmt.pct(predPosRate, 0) : '—'} /{' '}
                  {finite(actualPosRate) ? fmt.pct(actualPosRate, 0) : '—'}
                </dd>
              </div>
              <div className="cm-ticket-kv__row">
                <dt>{t('ticket.varianceRatio')}</dt>
                <dd className="cm-tabular">{vr != null ? `VR ${fmt.num(vr, 2)}` : '—'}</dd>
              </div>
              <div className="cm-ticket-kv__row">
                <dt>{t('ticket.dailySharpeDiag')}</dt>
                <dd className="cm-tabular">{finite(dailySharpe) ? fmt.num(dailySharpe, 2) : '—'}</dd>
              </div>
            </dl>
          </details>
        </div>
      </section>
    </aside>
  );
});
