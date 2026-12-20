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

function formatPrice(value: number | null | undefined): string {
  if (!finite(value)) return '—';
  return `$${value.toFixed(2)}`;
}

function formatSignedPct(pctValue: number | null | undefined, digits = 2): string {
  if (!finite(pctValue)) return '—';
  if (Math.abs(pctValue) < 0.005) return `0.${'0'.repeat(digits)}%`;
  return `${pctValue > 0 ? '+' : ''}${pctValue.toFixed(digits)}%`;
}

function formatSignedDecimalReturn(decimalValue: number | null | undefined, digits = 2): string {
  if (!finite(decimalValue)) return '—';
  return formatSignedPct(decimalValue * 100, digits);
}

function stanceMeta(stance: LongTermStance | string | null | undefined, tr = false): {
  glyph: string;
  textClass: string;
  label: string;
} {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH' || norm === 'OVERWEIGHT' || norm === 'STRONG_OVERWEIGHT') {
    const label = tr
      ? (norm === 'STRONG_OVERWEIGHT' ? 'GÜÇLÜ AĞIRLIK' : norm === 'OVERWEIGHT' ? 'AĞIRLIK ARTIR' : 'BOĞA')
      : norm.replace('_', ' ');
    return { glyph: '▲', textClass: 'cm-tone-good', label };
  }
  if (norm === 'BEARISH' || norm === 'UNDERWEIGHT' || norm === 'STRONG_UNDERWEIGHT') {
    const label = tr
      ? (norm === 'STRONG_UNDERWEIGHT' ? 'DÜŞÜK AĞIRLIK' : norm === 'UNDERWEIGHT' ? 'AĞIRLIK AZALT' : 'AYI')
      : norm.replace('_', ' ');
    return { glyph: '▼', textClass: 'cm-tone-bad', label };
  }
  return { glyph: '■', textClass: 'cm-tone-copper', label: tr ? 'NÖTR' : 'NEUTRAL' };
}

function positionOnRange(value: number, low: number, high: number): number {
  if (!finite(value) || !finite(low) || !finite(high) || high <= low) return 50;
  return Math.max(2, Math.min(98, ((value - low) / (high - low)) * 100));
}

function horizonTabLabel(key: string, forecast: LongTermHorizonForecast | undefined, locale: 'en' | 'tr'): string {
  if (locale === 'en' && forecast?.horizon_label) return forecast.horizon_label;
  if (key === '20D') return locale === 'tr' ? '1 Ay (20G)' : '1 Month (20D)';
  if (key === '60D') return locale === 'tr' ? '1 Çeyrek (60G)' : '1 Quarter (60D)';
  if (key === '120D') return locale === 'tr' ? '6 Ay (120G)' : '6 Months (120D)';
  return key;
}

function horizonBadge(key: string, forecast?: LongTermHorizonForecast): string {
  if (forecast) return `${forecast.horizon_weeks}W`;
  if (key === '120D') return '26W';
  if (key === '60D') return '12W';
  return '4W';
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
  commentary = null,
  isLoading = false,
  isError = false,
  isFetching = false,
  onRefresh,
}: LongTermOutlookPanelProps) {
  const { t, locale } = usePreferences();
  const tr = locale === 'tr';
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
          label: horizonTabLabel(key, forecast, locale),
          badge: horizonBadge(key, forecast),
        };
      }),
    [availableHorizons, data?.horizons, locale],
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
        description="Retrieving latest persisted structural forecast and macro scorecard."
        compact
      />
    );
  }

  if (isError && !data) {
    return (
      <ViewState
        kind="error"
        title={t('lt.errorTitle')}
        description="Check again to retrieve the 1-Month (20D) and 1-Quarter (60D) structural outlook."
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label="Try again" /> : undefined}
        compact
      />
    );
  }

  if (!data || data.status === 'unavailable' || !activeForecast) {
    return (
      <ViewState
        kind="empty"
        title={t('lt.emptyTitle')}
        description={
          data?.message ||
          '1-Month (20D) and 1-Quarter (60D) structural outlook snapshots will appear once the pipeline worker runs.'
        }
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label="Check snapshot" /> : undefined}
        compact
      />
    );
  }

  const stance = stanceMeta(activeForecast.institutional_rating ?? activeForecast.stance, tr);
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
  const valuationLabel = tr
    ? (valRaw === 'UNDERVALUED' ? 'UCUZ' : valRaw === 'OVERVALUED' ? 'PAHALI' : 'ADİL DEĞER')
    : valRaw.replace('_', ' ');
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
          ariaLabel={tr ? 'Uzun vade tahmin ufku' : 'Long-term forecast horizon'}
          size="sm"
          variant="underline"
        />

        {activeValidation ? (
          <div className="cm-lt-proof cm-tabular" data-testid="long-term-validation-badge">
            <span className="cm-lt-proof__badge">
              <ShieldCheck size={13} aria-hidden="true" />
              <span>{tr ? 'Backtest Edildi' : 'Backtested'}</span>
            </span>
            <span>
              {tr ? 'Doğruluk' : 'Accuracy'} <strong>{(activeValidation.directional_accuracy * 100).toFixed(1)}%</strong>
            </span>
            {finite(activeValidation.scenario_profit_factor) ? (
              <span>
                {tr ? 'Kâr Faktörü' : 'Profit Factor'}{' '}
                <strong className={activeValidation.scenario_profit_factor >= 1.3 ? 'cm-tone-good' : ''}>
                  {activeValidation.scenario_profit_factor.toFixed(2)}
                </strong>
              </span>
            ) : (
              <span>
                Sharpe{' '}
                <strong className={activeValidation.sharpe_ratio >= 0 ? 'cm-tone-good' : 'cm-tone-bad'}>
                  {activeValidation.sharpe_ratio.toFixed(2)}
                </strong>
              </span>
            )}
            <span>
              {tr ? '%80 Bant' : '80% Band'} <strong>{(activeValidation.pi80_coverage * 100).toFixed(0)}%</strong>
            </span>
          </div>
        ) : (
          <span className="cm-muted-note">{tr ? 'Backtest özeti bekleniyor' : 'Backtest summary pending'}</span>
        )}
      </div>

      {/* Structural Summary Band (borderless hairline strip) */}
      <div className="cm-macro-summary">
        <div className="cm-macro-summary__lead">
          <div className="cm-lt-kicker">
            <span>
              {isRegimeMode
                ? `${horizonTabLabel(activeHorizonKey, activeForecast, locale)} ${tr ? 'Rejimi' : 'Regime'}`
                : isActiveSignal
                  ? `${horizonTabLabel(activeHorizonKey, activeForecast, locale)} ${isBullish ? (tr ? 'Boğa Hedefi' : 'Bull Target') : (tr ? 'Ayı Hedefi' : 'Bear Target')}`
                  : `${horizonTabLabel(activeHorizonKey, activeForecast, locale)} ${tr ? 'Bekleme Bölgesi' : 'Hold Zone'}`}
            </span>
            {isRegimeMode && activeHorizonKey !== '120D' && (
              <span className="cm-tone-copper normal-case tracking-normal">· {tr ? 'Yalnızca rejim' : 'Regime only'}</span>
            )}
            {activeForecast.target_date && (
              <span className="normal-case tracking-normal cm-font-mono">· {tr ? 'Hedef' : 'Target'} {activeForecast.target_date}</span>
            )}
          </div>

          {isRegimeMode ? (
            <div className="cm-macro-headline-row">
              <span className={clsx('cm-lt-headline cm-display-serif', stance.textClass)} data-testid="lt-valuation-regime">
                {valuationLabel}
              </span>
              {isActiveSignal ? (
                <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)} data-testid="lt-scenario-zone">
                  {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)} ({formatSignedDecimalReturn(zoneStartRet)} {tr ? '–' : 'to'}{' '}
                  {formatSignedDecimalReturn(zoneEndRet)})
                </span>
              ) : (
                <span className="cm-macro-zone-sub cm-tabular" data-testid="lt-hold-zone">
                  {tr ? 'Bekleme Bölgesi' : 'Hold Zone'} {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
                </span>
              )}
            </div>
          ) : isActiveSignal ? (
            <div className="cm-macro-headline-row" data-testid="lt-scenario-zone">
              <span className={clsx('cm-lt-headline cm-tabular', zoneToneClass)}>
                {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)}
              </span>
              <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)}>
                {formatSignedDecimalReturn(zoneStartRet)} {tr ? '–' : 'to'} {formatSignedDecimalReturn(zoneEndRet)}
              </span>
            </div>
          ) : (
            <div className="cm-macro-headline-row" data-testid="lt-hold-zone">
              <span className="cm-lt-headline cm-display-serif">{tr ? 'Bekleme Bölgesi' : 'Hold Zone'}</span>
              <span className="cm-macro-zone-sub cm-tabular">
                {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
              </span>
            </div>
          )}

          <div className="cm-lt-subline cm-tabular">
            <span>
              {tr ? 'Medyan' : 'Median'}{' '}
              <strong className={moveToneClass} data-testid="lt-target-price">
                {formatPrice(activeForecast.target_price_q50)}
              </strong>{' '}
              (<span className={moveToneClass} data-testid="lt-expected-move">
                {formatSignedPct(activeForecast.expected_return_pct)}
              </span>)
            </span>
            <span>· Spot {formatPrice(activeForecast.reference_price)}</span>
            {isActiveSignal && invPrice != null ? (
              <span>· {tr ? 'İptal' : 'Invalidation'} {formatPrice(invPrice)}</span>
            ) : (
              <span>· {tr ? 'Net üstünlük yok' : 'No clear edge'}</span>
            )}
          </div>
        </div>

        <div className="cm-macro-summary__range">
          <div className="cm-weekly-range-head">
            <span>{tr ? 'Çekirdek Aralık (%50)' : 'Core Range (50%)'}</span>
            <span className="cm-tabular">
              {finite(displayAsymmetry) ? `R/R ${displayAsymmetry.toFixed(2)}x · ` : ''}
              {tr ? '%80 Aralık' : '80% Range'}: {formatPrice(activeForecast.price_q10)} – {formatPrice(activeForecast.price_q90)}
            </span>
          </div>
          <div className="cm-quantile-spectrum">
            <div className="cm-quantile-bound">
              <small>{isBearish ? (tr ? 'AYI HEDEFİ' : 'BEAR TARGET') : isBullish ? (tr ? 'İPTAL' : 'INVALIDATION') : (tr ? 'ALT ÇEKİRDEK' : 'CORE LOW')}</small>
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
                    title={`Reference ${formatPrice(activeForecast.reference_price)}`}
                  />
                )}
                <span className="cm-quantile-median-dot" style={{ left: `${q50Pct}%` }} />
              </div>
            </div>
            <div className="cm-quantile-bound cm-quantile-bound--high">
              <small>{isBullish ? (tr ? 'BOĞA HEDEFİ' : 'BULL TARGET') : isBearish ? (tr ? 'İPTAL' : 'INVALIDATION') : (tr ? 'ÜST ÇEKİRDEK' : 'CORE HIGH')}</small>
              <span className="cm-tabular cm-tone-good">{formatPrice(activeForecast.price_q75)}</span>
              <small className="cm-tabular">{formatSignedDecimalReturn(activeForecast.return_q75)}</small>
            </div>
          </div>
          {activeForecast.invalidation_trigger && (
            <p className="cm-macro-invalidation cm-tabular" data-testid="lt-invalidation-trigger">
              {activeForecast.invalidation_trigger}
            </p>
          )}
        </div>

        <div className="cm-macro-summary__odds">
          <div className="cm-macro-rating-row">
            <span className={clsx('cm-consensus-readout', stance.textClass)} data-testid="lt-stance-readout">
              <span aria-hidden="true">{stance.glyph}</span>
              <span>{stance.label}</span>
            </span>
            <span className="cm-macro-edge-cue" data-testid="lt-edge-cue">
              {stance.label === (tr ? 'NÖTR' : 'NEUTRAL') ? (tr ? 'Net üstünlük yok' : 'No clear edge') : (tr ? 'Aktif kurulum' : 'Active setup')}
            </span>
          </div>

          <div
            className="cm-tactical-prob-bar"
            role="img"
            aria-label={`Scenario odds: Bullish ${bullPct.toFixed(0)}%, Neutral ${neuPct.toFixed(0)}%, Bearish ${bearPct.toFixed(0)}%`}
          >
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bull" style={{ flexGrow: Math.max(0.01, bullPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--flat" style={{ flexGrow: Math.max(0.01, neuPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bear" style={{ flexGrow: Math.max(0.01, bearPct) }} />
          </div>

          <div className="cm-macro-odds-meta cm-tabular">
            <span className="cm-tone-good">{tr ? 'Boğa' : 'Bull'} {bullPct.toFixed(0)}%</span>
            <span className="cm-tone-copper">{tr ? 'Nötr' : 'Neu'} {neuPct.toFixed(0)}%</span>
            <span className="cm-tone-bad">{tr ? 'Ayı' : 'Bear'} {bearPct.toFixed(0)}%</span>
          </div>

          <div className="cm-macro-conviction cm-tabular" data-testid="lt-conviction-readout">
            {activeForecast.conviction_label} {tr ? 'güven' : 'conviction'} · {Math.round(activeForecast.conviction * 100)}%
            <small> · ±{activeForecast.regime_threshold_pct.toFixed(1)}% {tr ? 'bant' : 'band'}</small>
          </div>
        </div>
      </div>

      {/* Middle 55% / 45% Split separated by ONE vertical 1px hairline */}
      <div className="cm-macro-split" data-testid="long-term-macro-scorecard">
        <div className="cm-macro-split__left">
          <CopperRadarCard
            scorecard={data.macro_scorecard}
            opportunities={commentary?.sections?.opportunities}
            risks={commentary?.sections?.risks}
            biasWarning={commentary?.sections?.bias_warning}
          />
        </div>

        <div className="cm-macro-split__right">
          <div className="cm-macro-tables-head">
            <span className="cm-radar-card__eyebrow">{tr ? 'Makro Zemin' : 'Macro Backdrop'}</span>
            <h3>{tr ? 'Temel Göstergeler' : 'Fundamental Indicators'}</h3>
          </div>

          {hasRightTables ? (
            <div className="cm-macro-tables-stack">
              {pillarsWithMetrics.map((pillar) => {
                const pMeta = stanceMeta(pillar.stance, tr);
                return (
                  <div key={pillar.key} className="cm-macro-table-group">
                    <div className="cm-macro-table-group__head">
                      <span>{pillar.label}</span>
                      <span className={clsx('cm-tabular', pMeta.textClass)}>
                        {pMeta.glyph} {pillar.score_pct}/100
                      </span>
                    </div>
                    <table className="cm-hairline-table">
                      <caption className="sr-only">{pillar.label} metrics</caption>
                      <tbody>
                        {pillar.metrics.map((metric) => {
                          const mTone = stanceMeta(metric.signal, tr);
                          return (
                            <tr key={metric.name}>
                              <th scope="row">{metric.name}</th>
                              <td className="cm-tabular">{metric.formatted_value}</td>
                              <td className={clsx('cm-hairline-table__sig', mTone.textClass)}>
                                <span aria-hidden="true">{mTone.glyph}</span> {metric.signal}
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
                    <span>{tr ? 'Aktif Komite Ana Sürücüleri' : 'Active Committee Key Drivers'}</span>
                    <span className="cm-font-mono">{activeHorizonKey}</span>
                  </div>
                  <table className="cm-hairline-table">
                    <caption className="sr-only">Active committee key drivers</caption>
                    <thead>
                      <tr>
                        <th scope="col">{tr ? 'Sürücü' : 'Driver'}</th>
                        <th scope="col">{tr ? 'Z-Skor' : 'Z-Score'}</th>
                        <th scope="col">{tr ? 'Katkı' : 'Contrib.'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeForecast.key_drivers.map((drv) => {
                        const drvMeta = stanceMeta(drv.direction, tr);
                        return (
                          <tr key={drv.feature}>
                            <th scope="row" title={drv.feature}>
                              <span className="cm-driver-label">{drv.label}</span>
                              {drv.pillar && <small className="cm-driver-pillar">{drv.pillar.replace(/_/g, ' ')}</small>}
                            </th>
                            <td className="cm-tabular">
                              {drv.z_score >= 0 ? '+' : ''}
                              {drv.z_score.toFixed(2)}σ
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
              {tr ? 'Ayrıntılı gösterge satırları ve komite sürücüleri anlık görüntü dolduğunda görünecek.' : 'Detailed pillar indicator rows and active committee drivers will appear once populated in the snapshot.'}
            </p>
          )}
        </div>
      </div>

      {/* Technical Committee, Validation & Data Provenance disclosure */}
      <details className="cm-chart-table cm-macro-disclosure" data-testid="lt-technical-details">
        <summary>{tr ? 'Model ve backtest detayları' : 'Model & backtest details'}</summary>
        <div className="mt-3 space-y-4">
          <div className="cm-weekly-meta-grid">
            {hasCommitteeBreakdown ? (
              <>
                <div>
                  <span>
                    {isTabmCcc ? 'TabM-CCC' : 'TabM-Quantile'} ({(neuralWeight * 100).toFixed(0)}%)
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(neuralReturn)}</strong>
                </div>
                <div>
                  <span>
                    {activeTreeLabel} ({((comp.tree_weight ?? 0.35) * 100).toFixed(0)}%)
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(activeTreeReturn)}</strong>
                </div>
                {hasActiveSignMag ? (
                  <div>
                    <span>Sign×Mag ({((comp.sign_magnitude_weight ?? 0) * 100).toFixed(0)}%)</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.sign_magnitude_return)}</strong>
                  </div>
                ) : comp.macro_ridge_weight > 0.01 ? (
                  <div>
                    <span>Ridge Macro ({(comp.macro_ridge_weight * 100).toFixed(0)}%)</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                  </div>
                ) : (
                  <div>
                    <span>Damped Theta ({(comp.theta_weight * 100).toFixed(0)}%)</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                  </div>
                )}
                <div>
                  <span>{finite(comp.consensus_agreement) ? 'Horizon σ · Cons' : 'Horizon σ · α'}</span>
                  <strong className="cm-tabular">
                    {(comp.horizon_vol * 100).toFixed(1)}%
                    {finite(comp.consensus_agreement)
                      ? ` · ${(comp.consensus_agreement * 100).toFixed(0)}%`
                      : finite(comp.shrinkage_alpha)
                        ? ` · α=${comp.shrinkage_alpha.toFixed(2)}`
                        : ''}
                    {comp.cqr_applied ? ' · CQR' : ''}
                  </strong>
                </div>
              </>
            ) : (
              <>
                <div>
                  <span>Macro Ridge ({(comp.macro_ridge_weight * 100).toFixed(0)}%)</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                </div>
                <div>
                  <span>Damped Theta ({(comp.theta_weight * 100).toFixed(0)}%)</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                </div>
                <div>
                  <span>Horizon Volatility (σ)</span>
                  <strong className="cm-tabular">
                    {(comp.horizon_vol * 100).toFixed(1)}% · Ann. {(comp.realized_vol_annualized * 100).toFixed(1)}%
                  </strong>
                </div>
              </>
            )}
          </div>

          {activeValidation && (
            <div className="cm-macro-val-strip cm-tabular">
              <span>
                Purged WF · {activeValidation.n_folds}F · gap {activeValidation.purge_gap_weeks}w · √
                {Math.round(activeValidation.annualisation)}
              </span>
              <span>MAE/Naive <strong>{activeValidation.mae_vs_naive_zero.toFixed(3)}</strong></span>
              {finite(activeValidation.magnitude_ratio) && (
                <span>MagR <strong>{activeValidation.magnitude_ratio.toFixed(2)}</strong></span>
              )}
              <span>Sharpe <strong>{activeValidation.sharpe_ratio.toFixed(2)}</strong></span>
              {finite(activeValidation.sized_sharpe_ratio) && (
                <span>Sized Sh <strong>{activeValidation.sized_sharpe_ratio.toFixed(2)}</strong></span>
              )}
              {finite(activeValidation.crps_skill) && (
                <span>CRPS <strong>{activeValidation.crps_skill >= 0 ? '+' : ''}{(activeValidation.crps_skill * 100).toFixed(1)}%</strong></span>
              )}
              {finite(activeValidation.ccc) && (
                <span>CCC <strong>{activeValidation.ccc >= 0 ? '+' : ''}{activeValidation.ccc.toFixed(2)}</strong></span>
              )}
              {finite(activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) && (
                <span>RH40 <strong>{(((activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) as number) * 100).toFixed(0)}%</strong></span>
              )}
              {finite(activeValidation.delta_cer_bps) && (
                <span>ΔCER <strong>{activeValidation.delta_cer_bps > 0 ? '+' : ''}{activeValidation.delta_cer_bps.toFixed(0)}bps</strong></span>
              )}
            </div>
          )}

          {(data.data_window || data.as_of_date) && (
            <div className="cm-macro-provenance cm-tabular">
              <span>
                {data.data_window
                  ? `${data.data_window.start_date ?? '—'} to ${data.data_window.end_date ?? '—'} · ${data.data_window.weekly_bars} weeks (${data.data_window.years_covered.toFixed(1)}y)${data.data_window.fred_macro_enabled ? ' · FRED' : ''}${data.data_window.physical_data_enabled ? ' · LME' : ''}${data.data_window.cot_positioning_enabled ? ' · COT' : ''}`
                  : 'Weekly macro committee'}
              </span>
              <span className="cm-font-mono">
                {data.model_version ?? 'lt_committee_v5'}
                {data.as_of_date ? ` · As of ${data.as_of_date}` : ''}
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
