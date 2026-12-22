import { useMemo, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import clsx from 'clsx';
import type {
  CommentaryResponse,
  LongTermHorizonForecast,
  LongTermHorizonKey,
  LongTermMacroPillar,
  LongTermOutlookResponse,
  LongTermStance,
} from '../../types';
import { DEFAULT_COPPER_SYMBOL } from '../../config/instruments';
import { useCuprumFeed } from '../../contexts/CuprumContext';
import { usePreferences } from '../../contexts/PreferencesContext';
import {
  localizeConvictionLabel,
  localizeHorizonLabel,
  localizeLongTermDriverLabel,
  localizeLongTermMessage,
  localizePillarLabel,
  localizeScorecardMetricName,
  localizeStance,
  localizeValuationRegime,
} from '../../i18n/domain';
import type { TranslationKey } from '../../i18n/locales/en';
import { useLongTermOutlook } from '../../hooks/useQueries';
import { SegmentedTabs, type SegmentedTabOption } from '../../components/ui/SegmentedTabs';
import { ViewState } from '../../components/ui/ViewState';
import { RefreshButton } from '../../components/ui/RefreshButton';
import { CopperRadarCard } from '../dashboard/CopperRadarCard';

const CANONICAL_PILLAR_ORDER = [
  'trend_structure',
  'usd_macro',
  'china_industrial_demand',
  'cross_asset_confirmation',
  'physical_positioning',
] as const;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function stanceTone(stance: LongTermStance | string | null | undefined): {
  glyph: string;
  textClass: string;
  isNeutral: boolean;
} {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH' || norm === 'OVERWEIGHT' || norm === 'STRONG_OVERWEIGHT') {
    return { glyph: '▲', textClass: 'cm-tone-good', isNeutral: false };
  }
  if (norm === 'BEARISH' || norm === 'UNDERWEIGHT' || norm === 'STRONG_UNDERWEIGHT') {
    return { glyph: '▼', textClass: 'cm-tone-bad', isNeutral: false };
  }
  return { glyph: '■', textClass: 'cm-tone-copper', isNeutral: true };
}

function positionOnRange(value: number, low: number, high: number): number {
  if (!finite(value) || !finite(low) || !finite(high) || high <= low) return 50;
  return Math.max(2, Math.min(98, ((value - low) / (high - low)) * 100));
}

function horizonTabLabel(
  key: string,
  forecast: LongTermHorizonForecast | undefined,
  locale: 'en' | 'tr',
  t: (k: TranslationKey) => string,
): string {
  if (locale === 'en' && forecast?.horizon_label) return forecast.horizon_label;
  if (key === '20D') return t('lt.h20');
  if (key === '60D') return t('lt.h60');
  if (key === '120D') return t('lt.h120');
  return localizeHorizonLabel(forecast?.horizon_label || key, locale);
}

function horizonBadge(
  key: string,
  forecast: LongTermHorizonForecast | undefined,
  t: (k: TranslationKey, p?: Record<string, string | number>) => string,
): string {
  if (forecast) return t('lt.weeksBadge', { w: forecast.horizon_weeks });
  if (key === '120D') return t('lt.weeksBadge', { w: 26 });
  if (key === '60D') return t('lt.weeksBadge', { w: 12 });
  return t('lt.weeksBadge', { w: 4 });
}

export interface LongTermOutlookPanelProps {
  data?: LongTermOutlookResponse | null;
  commentary?: CommentaryResponse | null;
  isLoading?: boolean;
  isError?: boolean;
  isFetching?: boolean;
  onRefresh?: () => void;
}

export function LongTermOutlookPanel({
  data,
  commentary: _commentary = null,
  isLoading = false,
  isError = false,
  isFetching = false,
  onRefresh,
}: LongTermOutlookPanelProps) {
  const { t, readyLocale, fmt } = usePreferences();
  const formatPrice = (v: number | null | undefined) => (finite(v) ? fmt.price(v, 2) : '—');
  const formatSignedPct = (pctValue: number | null | undefined, digits = 2) => {
    if (!finite(pctValue)) return '—';
    if (Math.abs(pctValue) < 0.005) return fmt.pct(0, digits, { isRatio: false });
    return fmt.pct(pctValue, digits, { signed: true, isRatio: false });
  };
  const formatSignedDecimalReturn = (decimalValue: number | null | undefined, digits = 2) =>
    finite(decimalValue) ? formatSignedPct(decimalValue * 100, digits) : '—';
  const availableHorizons = useMemo(() => {
    const isLtKey = (k: string): k is LongTermHorizonKey =>
      k === '20D' || k === '60D' || k === '120D';
    const keys = (data?.available_horizons ?? []).filter(isLtKey);
    if (keys.length > 0) return keys;
    const dictKeys = Object.keys(data?.horizons ?? {}).filter(isLtKey);
    return dictKeys.length > 0 ? dictKeys : (['20D', '60D', '120D'] as LongTermHorizonKey[]);
  }, [data?.available_horizons, data?.horizons]);

  const preferredDefault: LongTermHorizonKey =
    data?.default_horizon &&
    (availableHorizons as string[]).includes(data.default_horizon)
      ? (data.default_horizon as LongTermHorizonKey)
      : availableHorizons.includes('60D')
        ? '60D'
        : availableHorizons[0] ?? '20D';

  const [selectedHorizon, setSelectedHorizon] = useState<LongTermHorizonKey | null>(null);

  const activeHorizonKey: LongTermHorizonKey =
    selectedHorizon && availableHorizons.includes(selectedHorizon)
      ? selectedHorizon
      : preferredDefault;

  const horizonOptions: readonly SegmentedTabOption<LongTermHorizonKey>[] = useMemo(
    () =>
      availableHorizons.map((key) => {
        const forecast = data?.horizons?.[key];
        return {
          value: key,
          label: horizonTabLabel(key, forecast, readyLocale, t),
          badge: horizonBadge(key, forecast, t),
        };
      }),
    [availableHorizons, data?.horizons, readyLocale, t],
  );

  const activeForecast = data?.horizons?.[activeHorizonKey] ?? null;
  const activeValidation = data?.validation?.[activeHorizonKey] ?? null;

  const orderedPillars = useMemo(() => {
    const pillarsMap = data?.macro_scorecard?.pillars;
    if (!pillarsMap) return [];
    const seen = new Set<string>();
    const list: LongTermMacroPillar[] = [];
    for (const key of CANONICAL_PILLAR_ORDER) {
      const p = pillarsMap[key];
      if (p) {
        list.push(p);
        seen.add(key);
      }
    }
    for (const [key, p] of Object.entries(pillarsMap)) {
      if (!seen.has(key) && p) list.push(p);
    }
    return list;
  }, [data?.macro_scorecard?.pillars]);

  if (isLoading && !data) {
    return (
      <ViewState
        kind="loading"
        title={t('lt.loadingTitle')}
        description={t('lt.loadingDesc')}
        compact
      />
    );
  }

  if (isError && !data) {
    return (
      <ViewState
        kind="error"
        title={t('lt.errorTitle')}
        description={t('lt.errorDesc')}
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label={t('common.tryAgain')} /> : undefined}
        compact
      />
    );
  }

  if (!data || data.status === 'unavailable' || !activeForecast) {
    return (
      <ViewState
        kind="empty"
        title={t('lt.emptyTitle')}
        description={localizeLongTermMessage(data?.message, readyLocale, t)}
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label={t('lt.checkSnapshot')} /> : undefined}
        compact
      />
    );
  }

  const stanceRaw = activeForecast.institutional_rating ?? activeForecast.stance;
  const stance = { ...stanceTone(stanceRaw), label: localizeStance(stanceRaw || 'NEUTRAL', readyLocale, t) };
  const comp = activeForecast.components;
  const neuralReturn = comp.tabm_quantile_return ?? comp.mlp_plr_return;
  const secondTreeReturn = comp.lgbm_quantile_return ?? comp.xgboost_return;
  const hasTreeLeg = finite(comp.catboost_return) || finite(secondTreeReturn);
  const hasCommitteeBreakdown = finite(neuralReturn) && hasTreeLeg;
  const activeTreeReturn =
    finite(comp.catboost_return) && finite(secondTreeReturn)
      ? 0.5 * ((comp.catboost_return as number) + (secondTreeReturn as number))
      : finite(secondTreeReturn)
        ? secondTreeReturn
        : comp.catboost_return;
  const activeTreeLabel =
    finite(comp.catboost_return) && finite(secondTreeReturn)
      ? 'Quantile GBDT'
      : finite(secondTreeReturn)
        ? 'LightGBM-Q'
        : 'CatBoost-MQ';
  const neuralWeight = comp.tabm_weight ?? comp.mlp_weight ?? 0.45;
  const isTabmCcc =
    comp.sign_magnitude_weight != null ||
    comp.consensus_agreement != null ||
    data.model_version === 'lt_committee_v3' ||
    data.model_version === 'lt_committee_v4' ||
    data.model_version === 'lt_committee_v5';
  const hasActiveSignMag =
    comp.sign_magnitude_weight != null &&
    comp.sign_magnitude_weight > 0.005 &&
    finite(comp.sign_magnitude_return);
  const moveToneClass =
    Math.abs(activeForecast.expected_return_pct) < 0.005
      ? 'cm-tone-neutral'
      : activeForecast.expected_return_pct > 0
        ? 'cm-tone-good'
        : 'cm-tone-bad';

  const probSum = activeForecast.prob_bullish + activeForecast.prob_neutral + activeForecast.prob_bearish;
  const normScale = probSum > 0 ? 100 / probSum : 0;
  const bullPct = probSum > 0 ? activeForecast.prob_bullish * normScale : 33.4;
  const neuPct = probSum > 0 ? activeForecast.prob_neutral * normScale : 33.3;
  const bearPct = probSum > 0 ? activeForecast.prob_bearish * normScale : 33.3;

  const q50Pct = positionOnRange(activeForecast.target_price_q50, activeForecast.price_q25, activeForecast.price_q75);
  const refTickPct =
    activeForecast.reference_price >= activeForecast.price_q25 &&
    activeForecast.reference_price <= activeForecast.price_q75
      ? positionOnRange(activeForecast.reference_price, activeForecast.price_q25, activeForecast.price_q75)
      : null;

  const isRegimeMode =
    activeForecast.display_mode === 'regime_valuation' ||
    (activeForecast.display_mode == null &&
      (activeHorizonKey === '120D' ||
        (activeValidation != null &&
          (activeValidation.mae_vs_naive_zero > 1.08 ||
            Math.max(
              activeValidation.sharpe_ratio,
              activeValidation.sized_sharpe_ratio ?? activeValidation.sharpe_ratio,
            ) <= 0 ||
            (finite(activeValidation.magnitude_ratio) && activeValidation.magnitude_ratio < 0.25)))));
  const valRaw =
    activeForecast.valuation_regime ??
    (activeForecast.stance === 'BULLISH'
      ? 'UNDERVALUED'
      : activeForecast.stance === 'BEARISH'
        ? 'OVERVALUED'
        : 'FAIR_VALUE');
  const valuationLabel = localizeValuationRegime(valRaw, readyLocale, t);
  const displayAsymmetry = activeForecast.core_asymmetry_ratio ?? activeForecast.asymmetry_ratio;
  const isBearish = activeForecast.stance === 'BEARISH';
  const isBullish = activeForecast.stance === 'BULLISH';
  const isActiveSignal = (activeForecast.signal_active ?? (isBullish || isBearish)) && (isBullish || isBearish);
  const hasScenarioZone =
    isActiveSignal &&
    finite(activeForecast.scenario_mid_price) &&
    finite(activeForecast.scenario_target_price) &&
    finite(activeForecast.scenario_mid_return) &&
    finite(activeForecast.scenario_target_return);
  const zoneStartPrice = hasScenarioZone
    ? activeForecast.scenario_mid_price!
    : isBullish
      ? (activeForecast.target_price_q50 + activeForecast.price_q75) / 2
      : (activeForecast.target_price_q50 + activeForecast.price_q25) / 2;
  const zoneEndPrice = hasScenarioZone
    ? activeForecast.scenario_target_price!
    : isBullish
      ? activeForecast.price_q75
      : activeForecast.price_q25;
  const zoneStartRet = hasScenarioZone
    ? activeForecast.scenario_mid_return!
    : isBullish
      ? (activeForecast.expected_return + activeForecast.return_q75) / 2
      : (activeForecast.expected_return + activeForecast.return_q25) / 2;
  const zoneEndRet = hasScenarioZone
    ? activeForecast.scenario_target_return!
    : isBullish
      ? activeForecast.return_q75
      : activeForecast.return_q25;
  const invPrice = finite(activeForecast.invalidation_price)
    ? activeForecast.invalidation_price
    : isBullish
      ? activeForecast.price_q25
      : isBearish
        ? activeForecast.price_q75
        : null;
  const zoneToneClass = isBullish ? 'cm-tone-good' : 'cm-tone-bad';

  const pillarsWithMetrics = orderedPillars.filter((pillar) => pillar.metrics && pillar.metrics.length > 0);
  const hasRightTables = pillarsWithMetrics.length > 0 || activeForecast.key_drivers.length > 0;

  return (
    <div className="cm-macro-shell" data-testid="long-term-outlook-panel">
      {/* Top Structural Selector Bar (1px bottom hairline) */}
      <div className="cm-lt-topbar">
        <SegmentedTabs
          value={activeHorizonKey}
          onChange={setSelectedHorizon}
          options={horizonOptions}
          ariaLabel={t('lt.horizonAria')}
          size="sm"
          variant="underline"
        />

        {activeValidation ? (
          <div className="cm-lt-proof cm-tabular" data-testid="long-term-validation-badge">
            <span className="cm-lt-proof__badge">
              <ShieldCheck size={13} aria-hidden="true" />
              <span>{t('lt.backtested')}</span>
            </span>
            <span>
              {t('lt.accuracy')} <strong>{fmt.pct(activeValidation.directional_accuracy, 1)}</strong>
            </span>
            {finite(activeValidation.scenario_profit_factor) ? (
              <span>
                {t('lt.profitFactor')}{' '}
                <strong className={activeValidation.scenario_profit_factor >= 1.3 ? 'cm-tone-good' : ''}>
                  {fmt.num(activeValidation.scenario_profit_factor, 2)}
                </strong>
              </span>
            ) : (
              <span>
                Sharpe{' '}
                <strong className={activeValidation.sharpe_ratio >= 0 ? 'cm-tone-good' : 'cm-tone-bad'}>
                  {fmt.num(activeValidation.sharpe_ratio, 2)}
                </strong>
              </span>
            )}
            <span>
              {t('lt.band80')} <strong>{fmt.pct(activeValidation.pi80_coverage, 0)}</strong>
            </span>
          </div>
        ) : (
          <span className="cm-muted-note">{t('lt.backtestPending')}</span>
        )}
      </div>

      {/* Structural Summary Band (borderless hairline strip) */}
      <div className="cm-macro-summary">
        <div className="cm-macro-summary__lead">
          <div className="cm-lt-kicker">
            <span>
              {isRegimeMode
                ? t('lt.regimeTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })
                : isActiveSignal
                  ? t(isBullish ? 'lt.bullTargetTitle' : 'lt.bearTargetTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })
                  : t('lt.holdZoneTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })}
            </span>
            {isRegimeMode && activeHorizonKey !== '120D' && (
              <span className="cm-tone-copper normal-case tracking-normal">· {t('lt.regimeOnly')}</span>
            )}
            {activeForecast.target_date && (
              <span className="normal-case tracking-normal cm-font-mono">· {t('lt.target')} {activeForecast.target_date}</span>
            )}
          </div>

          {isRegimeMode ? (
            <div className="cm-macro-headline-row">
              <span className={clsx('cm-lt-headline cm-display-serif', stance.textClass)} data-testid="lt-valuation-regime">
                {valuationLabel}
              </span>
              {isActiveSignal ? (
                <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)} data-testid="lt-scenario-zone">
                  {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)} ({formatSignedDecimalReturn(zoneStartRet)} {t('common.to')}{' '}
                  {formatSignedDecimalReturn(zoneEndRet)})
                </span>
              ) : (
                <span className="cm-macro-zone-sub cm-tabular" data-testid="lt-hold-zone">
                  {t('lt.holdZone')} {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
                </span>
              )}
            </div>
          ) : isActiveSignal ? (
            <div className="cm-macro-headline-row" data-testid="lt-scenario-zone">
              <span className={clsx('cm-lt-headline cm-tabular', zoneToneClass)}>
                {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)}
              </span>
              <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)}>
                {formatSignedDecimalReturn(zoneStartRet)} {t('common.to')} {formatSignedDecimalReturn(zoneEndRet)}
              </span>
            </div>
          ) : (
            <div className="cm-macro-headline-row" data-testid="lt-hold-zone">
              <span className="cm-lt-headline cm-display-serif">{t('lt.holdZone')}</span>
              <span className="cm-macro-zone-sub cm-tabular">
                {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
              </span>
            </div>
          )}

          <div className="cm-lt-subline cm-tabular">
            <span>
              {t('lt.median')}{' '}
              <strong className={moveToneClass} data-testid="lt-target-price">
                {formatPrice(activeForecast.target_price_q50)}
              </strong>{' '}
              (<span className={moveToneClass} data-testid="lt-expected-move">
                {formatSignedPct(activeForecast.expected_return_pct)}
              </span>)
            </span>
            <span>· Spot {formatPrice(activeForecast.reference_price)}</span>
            {isActiveSignal && invPrice != null ? (
              <span>· {t('lt.invalidation')} {formatPrice(invPrice)}</span>
            ) : (
              <span>· {t('lt.noClearEdge')}</span>
            )}
          </div>
        </div>

        <div className="cm-macro-summary__range">
          <div className="cm-weekly-range-head">
            <span>{t('lt.coreRange50')}</span>
            <span className="cm-tabular">
              {finite(displayAsymmetry) ? `R/R ${fmt.num(displayAsymmetry, 2)}x · ` : ''}
              {t('lt.range80')}: {formatPrice(activeForecast.price_q10)} – {formatPrice(activeForecast.price_q90)}
            </span>
          </div>
          <div className="cm-quantile-spectrum">
            <div className="cm-quantile-bound">
              <small>{isBearish ? t('lt.bearTarget') : isBullish ? t('lt.invUpper') : t('lt.coreLow')}</small>
              <span className="cm-tabular cm-tone-bad">{formatPrice(activeForecast.price_q25)}</span>
              <small className="cm-tabular">{formatSignedDecimalReturn(activeForecast.return_q25)}</small>
            </div>
            <div className="cm-quantile-bar-wrap" aria-hidden="true">
              <div className="cm-quantile-bar-track">
                <div className="cm-quantile-bar-fill opacity-75" />
                {refTickPct !== null && (
                  <span
                    className="cm-quantile-zero-tick"
                    style={{ left: `${refTickPct}%` }}
                    title={t('lt.referenceTitle', { price: formatPrice(activeForecast.reference_price) })}
                  />
                )}
                <span className="cm-quantile-median-dot" style={{ left: `${q50Pct}%` }} />
              </div>
            </div>
            <div className="cm-quantile-bound cm-quantile-bound--high">
              <small>{isBullish ? t('lt.bullTarget') : isBearish ? t('lt.invUpper') : t('lt.coreHigh')}</small>
              <span className="cm-tabular cm-tone-good">{formatPrice(activeForecast.price_q75)}</span>
              <small className="cm-tabular">{formatSignedDecimalReturn(activeForecast.return_q75)}</small>
            </div>
          </div>
          {activeForecast.invalidation_trigger && (() => {
            const invBear = isBearish || (activeForecast.stance === 'NEUTRAL' && valRaw === 'OVERVALUED');
            const invBull = isBullish || (activeForecast.stance === 'NEUTRAL' && valRaw === 'UNDERVALUED');
            const alignedDir = invBear ? 'BEARISH' : invBull ? 'BULLISH' : null;
            const drivers = activeForecast.key_drivers ?? [];
            const rawInv = activeForecast.invalidation_trigger.trim();
            const extractedDriver =
              rawInv.match(/or if (.+?) (?:turns supportive|weakens)\.?$/i)?.[1]?.trim() ??
              rawInv.match(/or decisive shift in (.+?)\.?$/i)?.[1]?.trim() ??
              null;
            const matchedByLabel = extractedDriver
              ? drivers.find((d) => d.label.toLowerCase() === extractedDriver.toLowerCase())
              : undefined;
            const primaryDriver =
              matchedByLabel ??
              (!extractedDriver
                ? (alignedDir ? drivers.find((d) => d.direction === alignedDir) : undefined) ?? drivers[0] ?? null
                : null);
            const driverLabel = primaryDriver
              ? localizeLongTermDriverLabel(primaryDriver.feature, primaryDriver.label, readyLocale)
              : extractedDriver
                ? localizeLongTermDriverLabel(null, extractedDriver, readyLocale)
                : t('lt.invMacroFallback');
            const q25Text = formatPrice(activeForecast.price_q25);
            const q75Text = formatPrice(activeForecast.price_q75);
            const q25RetText = formatSignedDecimalReturn(activeForecast.return_q25, 1);
            const q75RetText = formatSignedDecimalReturn(activeForecast.return_q75, 1);
            const isTr = readyLocale === 'tr';
            return (
              <div
                className={clsx(
                  'cm-radar-strip cm-macro-invalidation cm-tabular',
                  invBear
                    ? 'cm-macro-invalidation--bear'
                    : invBull
                      ? 'cm-macro-invalidation--bull'
                      : 'cm-macro-invalidation--neutral',
                )}
                data-testid="lt-invalidation-trigger"
              >
                <div className="cm-macro-invalidation__head">
                  <span
                    className={clsx(
                      'cm-radar-badge',
                      invBear || invBull ? 'cm-radar-badge--active' : 'cm-radar-badge--watch',
                    )}
                  >
                    {invBear || invBull ? t('lt.invBadgeInvalidation') : t('lt.invBadgeBreakout')}
                  </span>{' '}
                  <span className="cm-radar-strip__window cm-tabular">
                    {horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t)}
                  </span>
                </div>
                <p className="cm-radar-strip__body cm-macro-invalidation__body">
                  {invBear ? (
                    isTr ? (
                      <>
                        <strong>{q75Text} üstü ({q75RetText})</strong> veya <strong>{driverLabel}</strong> destekleyiciye dönerse.
                      </>
                    ) : (
                      <>
                        <strong>Above {q75Text} ({q75RetText})</strong> or if <strong>{driverLabel}</strong> turns supportive.
                      </>
                    )
                  ) : invBull ? (
                    isTr ? (
                      <>
                        <strong>{q25Text} altı ({q25RetText})</strong> veya <strong>{driverLabel}</strong> zayıflarsa.
                      </>
                    ) : (
                      <>
                        <strong>Below {q25Text} ({q25RetText})</strong> or if <strong>{driverLabel}</strong> weakens.
                      </>
                    )
                  ) : isTr ? (
                    <>
                      <strong>{q25Text}–{q75Text}</strong> dışına kırılım veya <strong>{driverLabel}</strong> tarafında net yön.
                    </>
                  ) : (
                    <>
                      Breakout outside <strong>{q25Text}–{q75Text}</strong> or decisive shift in <strong>{driverLabel}</strong>.
                    </>
                  )}
                </p>
              </div>
            );
          })()}
        </div>

        <div className="cm-macro-summary__odds">
          <div className="cm-macro-rating-row">
            <span className={clsx('cm-consensus-readout', stance.textClass)} data-testid="lt-stance-readout">
              <span aria-hidden="true">{stance.glyph}</span>
              <span>{stance.label}</span>
            </span>
            <span className="cm-macro-edge-cue" data-testid="lt-edge-cue">
              {stance.isNeutral ? t('lt.noClearEdge') : t('lt.activeSetup')}
            </span>
          </div>

          <div
            className="cm-tactical-prob-bar"
            role="img"
            aria-label={t('lt.oddsAria', {
              bull: fmt.int(Math.round(bullPct)),
              neu: fmt.int(Math.round(neuPct)),
              bear: fmt.int(Math.round(bearPct)),
            })}
          >
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bull" style={{ flexGrow: Math.max(0.01, bullPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--flat" style={{ flexGrow: Math.max(0.01, neuPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bear" style={{ flexGrow: Math.max(0.01, bearPct) }} />
          </div>

          <div className="cm-macro-odds-meta cm-tabular">
            <span className="cm-tone-good">{t('lt.bullShort')} {fmt.pct(bullPct, 0, { isRatio: false })}</span>
            <span className="cm-tone-copper">{t('lt.neuShort')} {fmt.pct(neuPct, 0, { isRatio: false })}</span>
            <span className="cm-tone-bad">{t('lt.bearShort')} {fmt.pct(bearPct, 0, { isRatio: false })}</span>
          </div>

          <div className="cm-macro-conviction cm-tabular" data-testid="lt-conviction-readout">
            {t('lt.conviction', { label: fmt.upper(localizeConvictionLabel(activeForecast.conviction_label, readyLocale, t)) })} · {fmt.pct(activeForecast.conviction, 0)}
            <small> · ±{fmt.pct(activeForecast.regime_threshold_pct, 1, { isRatio: false })} {t('lt.band')}</small>
          </div>
        </div>
      </div>

      {/* Middle 55% / 45% Split separated by ONE vertical 1px hairline */}
      <div className="cm-macro-split" data-testid="long-term-macro-scorecard">
        <div className="cm-macro-split__left">
          <CopperRadarCard
            scorecard={data.macro_scorecard}
            horizonForecast={activeForecast}
            horizonKey={activeHorizonKey}
          />
        </div>

        <div className="cm-macro-split__right">
          <div className="cm-macro-tables-head">
            <span className="cm-radar-card__eyebrow">{t('lt.macroBackdrop')}</span>
            <h3>{t('lt.fundamentalIndicators')}</h3>
          </div>

          {hasRightTables ? (
            <div className="cm-macro-tables-stack">
              {pillarsWithMetrics.map((pillar) => {
                const pMeta = stanceTone(pillar.stance);
                const pLabel = localizePillarLabel(pillar.key, pillar.label, readyLocale, t);
                return (
                  <div key={pillar.key} className="cm-macro-table-group">
                    <div className="cm-macro-table-group__head">
                      <span>{pLabel}</span>
                      <span className={clsx('cm-tabular', pMeta.textClass)}>
                        {pMeta.glyph} {fmt.int(Math.round(pillar.score_pct))}/100
                      </span>
                    </div>
                    <table className="cm-hairline-table">
                      <caption className="sr-only">{t('lt.metricsCaption', { label: pLabel })}</caption>
                      <tbody>
                        {pillar.metrics.map((metric) => {
                          const mTone = stanceTone(metric.signal);
                          return (
                            <tr key={metric.name}>
                              <th scope="row">{localizeScorecardMetricName(metric.name, readyLocale)}</th>
                              <td className="cm-tabular">{metric.formatted_value}</td>
                              <td className={clsx('cm-hairline-table__sig', mTone.textClass)}>
                                <span aria-hidden="true">{mTone.glyph}</span> {localizeStance(metric.signal, readyLocale, t)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                );
              })}

              {activeForecast.key_drivers.length > 0 && (
                <div className="cm-macro-table-group">
                  <div className="cm-macro-table-group__head">
                    <span>{t('lt.committeeDrivers')}</span>
                    <span className="cm-font-mono">{activeHorizonKey.replace('D', t('chart.daySuffix'))}</span>
                  </div>
                  <table className="cm-hairline-table">
                    <caption className="sr-only">{t('lt.committeeDriversCaption')}</caption>
                    <thead>
                      <tr>
                        <th scope="col">{t('lt.colDriver')}</th>
                        <th scope="col">{t('lt.colZScore')}</th>
                        <th scope="col">{t('lt.colContrib')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeForecast.key_drivers.map((drv) => {
                        const drvMeta = stanceTone(drv.direction);
                        return (
                          <tr key={drv.feature}>
                            <th scope="row" title={drv.feature}>
                              <span className="cm-driver-label">
                                {localizeLongTermDriverLabel(drv.feature, drv.label, readyLocale)}
                              </span>
                              {drv.pillar && <small className="cm-driver-pillar">{localizePillarLabel(drv.pillar, drv.pillar.replace(/_/g, ' '), readyLocale, t)}</small>}
                            </th>
                            <td className="cm-tabular">
                              {fmt.num(drv.z_score, 2, { signed: true })}σ
                            </td>
                            <td className={clsx('cm-tabular cm-hairline-table__sig', drvMeta.textClass)}>
                              {drvMeta.glyph} {formatSignedDecimalReturn(drv.contribution_return)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ) : (
            <p className="cm-macro-empty-note">
              {t('lt.emptyIndicators')}
            </p>
          )}
        </div>
      </div>

      {/* Technical Committee, Validation & Data Provenance disclosure */}
      <details className="cm-chart-table cm-macro-disclosure" data-testid="lt-technical-details">
        <summary>{t('lt.techDetails')}</summary>
        <div className="mt-3 space-y-4">
          <div className="cm-weekly-meta-grid">
            {hasCommitteeBreakdown ? (
              <>
                <div>
                  <span>
                    {isTabmCcc ? 'TabM-CCC' : 'TabM-Quantile'} ({fmt.pct(neuralWeight, 0)})
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(neuralReturn)}</strong>
                </div>
                <div>
                  <span>
                    {activeTreeLabel} ({fmt.pct(comp.tree_weight ?? 0.35, 0)})
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(activeTreeReturn)}</strong>
                </div>
                {hasActiveSignMag ? (
                  <div>
                    <span>Sign×Mag ({fmt.pct(comp.sign_magnitude_weight ?? 0, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.sign_magnitude_return)}</strong>
                  </div>
                ) : comp.macro_ridge_weight > 0.01 ? (
                  <div>
                    <span>Ridge Macro ({fmt.pct(comp.macro_ridge_weight, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                  </div>
                ) : (
                  <div>
                    <span>Damped Theta ({fmt.pct(comp.theta_weight, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                  </div>
                )}
                <div>
                  <span>{finite(comp.consensus_agreement) ? t('lt.horizonVolCons') : t('lt.horizonVolAlpha')}</span>
                  <strong className="cm-tabular">
                    {fmt.pct(comp.horizon_vol, 1)}
                    {finite(comp.consensus_agreement)
                      ? ` · ${fmt.pct(comp.consensus_agreement, 0)}`
                      : finite(comp.shrinkage_alpha)
                        ? ` · α=${fmt.num(comp.shrinkage_alpha, 2)}`
                        : ''}
                    {comp.cqr_applied ? ' · CQR' : ''}
                  </strong>
                </div>
              </>
            ) : (
              <>
                <div>
                  <span>Macro Ridge ({fmt.pct(comp.macro_ridge_weight, 0)})</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                </div>
                <div>
                  <span>Damped Theta ({fmt.pct(comp.theta_weight, 0)})</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                </div>
                <div>
                  <span>{t('lt.horizonVol')}</span>
                  <strong className="cm-tabular">
                    {fmt.pct(comp.horizon_vol, 1)} · {t('lt.annLabel', { pct: fmt.pct(comp.realized_vol_annualized, 1) })}
                  </strong>
                </div>
              </>
            )}
          </div>

          {activeValidation && (
            <div className="cm-macro-val-strip cm-tabular">
              <span>
                {t('lt.purgedWf', {
                  folds: activeValidation.n_folds,
                  gap: activeValidation.purge_gap_weeks,
                  ann: Math.round(activeValidation.annualisation),
                })}
              </span>
              <span>MAE/Naive <strong>{fmt.num(activeValidation.mae_vs_naive_zero, 3)}</strong></span>
              {finite(activeValidation.magnitude_ratio) && (
                <span>MagR <strong>{fmt.num(activeValidation.magnitude_ratio, 2)}</strong></span>
              )}
              <span>Sharpe <strong>{fmt.num(activeValidation.sharpe_ratio, 2)}</strong></span>
              {finite(activeValidation.sized_sharpe_ratio) && (
                <span>Sized Sh <strong>{fmt.num(activeValidation.sized_sharpe_ratio, 2)}</strong></span>
              )}
              {finite(activeValidation.crps_skill) && (
                <span>CRPS <strong>{fmt.pct(activeValidation.crps_skill, 1, { signed: true })}</strong></span>
              )}
              {finite(activeValidation.ccc) && (
                <span>CCC <strong>{fmt.num(activeValidation.ccc, 2, { signed: true })}</strong></span>
              )}
              {finite(activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) && (
                <span>RH40 <strong>{fmt.pct((activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) as number, 0)}</strong></span>
              )}
              {finite(activeValidation.delta_cer_bps) && (
                <span>ΔCER <strong>{fmt.num(activeValidation.delta_cer_bps, 0, { signed: true })}bps</strong></span>
              )}
            </div>
          )}

          {(data.data_window || data.as_of_date) && (
            <div className="cm-macro-provenance cm-tabular">
              <span>
                {data.data_window
                  ? `${t('lt.dataWindow', {
                    start: data.data_window.start_date ?? '—',
                    end: data.data_window.end_date ?? '—',
                    bars: fmt.int(data.data_window.weekly_bars),
                    years: fmt.num(data.data_window.years_covered, 1),
                  })}${data.data_window.fred_macro_enabled ? ' · FRED' : ''}${data.data_window.physical_data_enabled ? ' · LME' : ''}${data.data_window.cot_positioning_enabled ? ' · COT' : ''}`
                  : t('lt.weeklyCommittee')}
              </span>
              <span className="cm-font-mono">
                {data.model_version ?? 'lt_committee_v5'}
                {data.as_of_date ? ` · ${t('lt.asOf', { date: data.as_of_date })}` : ''}
              </span>
            </div>
          )}
        </div>
      </details>
    </div>
  );
}

export function ConnectedLongTermOutlookPanel({
  symbol = DEFAULT_COPPER_SYMBOL,
  commentary = null,
}: {
  symbol?: string;
  commentary?: CommentaryResponse | null;
}) {
  const { data, isLoading, isError, isFetching, refetch } = useLongTermOutlook(symbol);
  const ltFeed = useMemo(() => ({ longTermOutlook: data ?? null }), [data]);
  useCuprumFeed(ltFeed);
  return (
    <LongTermOutlookPanel
      data={data}
      commentary={commentary}
      isLoading={isLoading}
      isError={isError}
      isFetching={isFetching}
      onRefresh={() => {
        void refetch();
      }}
    />
  );
}
