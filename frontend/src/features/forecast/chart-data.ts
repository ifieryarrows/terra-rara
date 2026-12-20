import type { DirectionalCorridorBlock, HistoryDataPoint, Tactical5DScenarioBlock, TFTAnalysisResponse, TFTDailyForecast } from '../../types';
import { formatNumber, formatPercent, formatPrice as formatLocalePrice, formatUtcDate, type Locale } from '../../i18n/format';
import { isForecastAligned, mapTftForecastRows } from '../../utils/forecast';

type ExtendedForecastSource = TFTDailyForecast & {
  price_q25?: number | null;
  price_q75?: number | null;
};

export interface PriceChartRow {
  date: string;
  price?: number | null;
  priceMedian?: number | null;
  priceQ10?: number | null;
  priceQ90?: number | null;
  priceQ25?: number | null;
  priceQ75?: number | null;
  priceQ02?: number | null;
  priceQ98?: number | null;
  priceRange?: [number, number];
  priceConvictionRange?: [number, number];
  directionalCorridorRange?: [number, number];
  isForecast?: boolean;
  day?: number;
  dailyReturn?: number | null;
  cumulativeReturn?: number | null;
  returnQ10?: number | null;
  returnQ90?: number | null;
}

export const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
export const formatPrice = (value: unknown, locale: Locale = 'en') =>
  finite(value) ? formatLocalePrice(locale, value, 4) : '—';

export function formatReturnPct(value: unknown, signed = true, locale: Locale = 'en'): string {
  if (!finite(value)) return '—';
  return formatPercent(locale, value, 2, { signed });
}

export function formatChartDate(value: string, compact = false, locale: Locale = 'en') {
  return formatUtcDate(locale, value, compact);
}

export function formatAxisPrice(value: unknown, decimals = 2, locale: Locale = 'en'): string {
  if (!finite(value)) return '—';
  return locale === 'en' ? `$${value.toFixed(decimals)}` : `$${formatNumber(locale, value, decimals)}`;
}

/**
 * Single source of truth for the 5D directional corridor / Hold Zone across Ticket and Chart.
 * Falls back cleanly to Gaussian Q25/Q75 derivation when older snapshots omit `directional_corridor`.
 */
export function resolveEffective5DCorridor(
  forecast: TFTAnalysisResponse | null,
  tactical5d?: Tactical5DScenarioBlock | null,
): DirectionalCorridorBlock | null {
  if (!forecast) return null;
  const degraded = forecast.quality_state === 'degraded' || forecast.model_state === 'retrain_required' || forecast.is_forecast_healthy === false;
  if (degraded) return null;

  const effectiveTactical = tactical5d ?? forecast.tactical_5d ?? forecast.weekly_forecast?.tactical_5d ?? null;
  const backendCorridor = forecast.weekly_forecast?.directional_corridor ?? null;
  const tacStance = effectiveTactical?.stance?.toUpperCase() ?? '';

  let mode: 'bull_target' | 'bear_target' | 'hold_zone';
  if (effectiveTactical?.enabled) {
    if (effectiveTactical.signal_active && tacStance === 'BULLISH') mode = 'bull_target';
    else if (effectiveTactical.signal_active && tacStance === 'BEARISH') mode = 'bear_target';
    else mode = 'hold_zone';
  } else if (backendCorridor?.mode === 'bull_target' || backendCorridor?.mode === 'bear_target' || backendCorridor?.mode === 'hold_zone') {
    mode = backendCorridor.mode;
  } else {
    mode = 'hold_zone';
  }

  if (backendCorridor && backendCorridor.mode === mode) {
    return backendCorridor;
  }

  const prediction = forecast.prediction;
  const med = forecast.primary_forecast_return ?? forecast.weekly_forecast?.expected_return ?? prediction?.weekly_return;
  if (!finite(med)) return null;

  const q10 = forecast.primary_forecast_q10 ?? forecast.weekly_forecast?.q10_return ?? prediction?.weekly_return_q10_calibrated;
  const q90 = forecast.primary_forecast_q90 ?? forecast.weekly_forecast?.q90_return ?? prediction?.weekly_return_q90_calibrated;
  const rawQ25 = forecast.weekly_forecast?.q25_return;
  const rawQ75 = forecast.weekly_forecast?.q75_return;

  let q25: number | null = finite(rawQ25) ? rawQ25 : null;
  let q75: number | null = finite(rawQ75) ? rawQ75 : null;
  if (q25 === null || q75 === null || !(q25 <= med && med <= q75)) {
    if (finite(q10) && finite(q90) && q10 <= med && med <= q90) {
      q25 = med - 0.526 * (med - q10);
      q75 = med + 0.526 * (q90 - med);
    } else {
      return null;
    }
  }

  const refPrice = prediction?.reference_price;
  const toPrice = (r: number | null) => (r !== null && finite(refPrice) && refPrice > 0 ? refPrice * (1 + r) : null);

  let zLo: number;
  let zHi: number;
  let invRet: number | null = null;
  let invPrice: number | null = null;

  if (mode === 'bull_target') {
    const midUpper = 0.5 * (med + q75);
    zLo = Math.min(midUpper, q75);
    zHi = Math.max(midUpper, q75);
    invRet = finite(effectiveTactical?.invalidation_return) ? effectiveTactical.invalidation_return : q25;
    invPrice = finite(effectiveTactical?.invalidation_price) ? effectiveTactical.invalidation_price : toPrice(q25);
  } else if (mode === 'bear_target') {
    const midLower = 0.5 * (med + q25);
    zLo = Math.min(q25, midLower);
    zHi = Math.max(q25, midLower);
    invRet = finite(effectiveTactical?.invalidation_return) ? effectiveTactical.invalidation_return : q75;
    invPrice = finite(effectiveTactical?.invalidation_price) ? effectiveTactical.invalidation_price : toPrice(q75);
  } else {
    zLo = Math.min(q25, q75);
    zHi = Math.max(q25, q75);
  }

  return {
    mode,
    zone_low_return: zLo,
    zone_high_return: zHi,
    zone_low_price: toPrice(zLo),
    zone_high_price: toPrice(zHi),
    invalidation_return: invRet,
    invalidation_price: invPrice,
    hold_low_return: Math.min(q25, q75),
    hold_high_return: Math.max(q25, q75),
    hold_low_price: toPrice(Math.min(q25, q75)),
    hold_high_price: toPrice(Math.max(q25, q75)),
  };
}

/** Display-only windowing. Forecast dates/prices and the exact baseline guard stay authoritative. */
export function preparePriceChart(
  history: HistoryDataPoint[],
  forecast: TFTAnalysisResponse | null,
  count: number,
  tactical5d?: Tactical5DScenarioBlock | null,
) {
  const valid = history.filter(point => finite(point.price));
  const recent = valid.slice(-count);
  const last = recent[recent.length - 1];
  const prediction = forecast?.prediction;
  const degraded = forecast?.quality_state === 'degraded' || forecast?.model_state === 'retrain_required' || forecast?.is_forecast_healthy === false;
  const aligned = !!last && isForecastAligned(prediction?.reference_price_date, last.date);
  const forecastRows = !degraded && aligned ? mapTftForecastRows(prediction?.daily_forecasts ?? [], prediction?.reference_price_date) : [];
  const hasForecast = forecastRows.some(row => [row.priceMedian, row.priceQ10, row.priceQ90].some(finite));
  const refPrice = finite(prediction?.reference_price) && prediction.reference_price > 0
    ? prediction.reference_price
    : (last?.price ?? null);

  const sourceByDate = new Map<string, ExtendedForecastSource>();
  for (const item of (prediction?.daily_forecasts ?? []) as ExtendedForecastSource[]) {
    if (item.forecast_date) sourceByDate.set(item.forecast_date, item);
  }

  const effectiveTactical = tactical5d ?? forecast?.tactical_5d ?? forecast?.weekly_forecast?.tactical_5d ?? null;
  const tacStance = effectiveTactical?.stance?.toUpperCase() ?? '';
  const tacActive = Boolean(effectiveTactical?.signal_active && (tacStance === 'BULLISH' || tacStance === 'BEARISH'));
  const backendCorridor = !degraded ? (forecast?.weekly_forecast?.directional_corridor ?? null) : null;
  const backendMode = backendCorridor?.mode;
  const corridorMode: 'bull_target' | 'bear_target' | 'hold_zone' = tacActive
    ? (tacStance === 'BULLISH' ? 'bull_target' : 'bear_target')
    : backendMode === 'bull_target' || backendMode === 'bear_target' || backendMode === 'hold_zone'
      ? backendMode
      : 'hold_zone';

  const rows: PriceChartRow[] = recent.map(point => ({ date: point.date, price: point.price }));
  if (hasForecast && last) {
    Object.assign(rows[rows.length - 1], {
      priceMedian: last.price,
      priceQ10: last.price,
      priceQ90: last.price,
      priceQ25: last.price,
      priceQ75: last.price,
      priceConvictionRange: [last.price, last.price] as [number, number],
      directionalCorridorRange: [last.price, last.price] as [number, number],
    });
    rows.push(...forecastRows.map((row, index) => {
      const src = sourceByDate.get(row.date);
      const day = finite(src?.day) ? src.day : index + 1;
      const dailyReturn = finite(src?.daily_return) ? src.daily_return : null;
      const cumulativeReturn = finite(src?.cumulative_return)
        ? src.cumulative_return
        : (finite(row.priceMedian) && finite(refPrice) && refPrice > 0 ? row.priceMedian / refPrice - 1 : null);
      const returnQ10 = finite(row.priceQ10) && finite(refPrice) && refPrice > 0 ? row.priceQ10 / refPrice - 1 : null;
      const returnQ90 = finite(row.priceQ90) && finite(refPrice) && refPrice > 0 ? row.priceQ90 / refPrice - 1 : null;
      const priceQ02 = finite(src?.price_q02) ? src.price_q02 : null;
      const priceQ98 = finite(src?.price_q98) ? src.price_q98 : null;

      let priceQ25: number | null | undefined;
      let priceQ75: number | null | undefined;
      let priceConvictionRange: [number, number] | undefined;

      if (finite(src?.price_q25) && finite(src?.price_q75) && src.price_q25 <= src.price_q75) {
        priceQ25 = src.price_q25;
        priceQ75 = src.price_q75;
        priceConvictionRange = [priceQ25, priceQ75];
      } else if (
        finite(row.priceQ10)
        && finite(row.priceMedian)
        && finite(row.priceQ90)
        && row.priceQ10 <= row.priceMedian
        && row.priceMedian <= row.priceQ90
      ) {
        // 50% IQR conviction core derived symmetrically inside valid non-crossed Q10–Q50–Q90 bounds.
        priceQ25 = row.priceMedian - 0.526 * (row.priceMedian - row.priceQ10);
        priceQ75 = row.priceMedian + 0.526 * (row.priceQ90 - row.priceMedian);
        priceConvictionRange = [priceQ25, priceQ75];
      }

      let directionalCorridorRange: [number, number] | undefined;
      if (finite(priceQ25) && finite(priceQ75) && finite(row.priceMedian)) {
        let lo: number;
        let hi: number;
        if (corridorMode === 'bull_target') {
          lo = 0.5 * (row.priceMedian + priceQ75);
          hi = priceQ75;
        } else if (corridorMode === 'bear_target') {
          lo = priceQ25;
          hi = 0.5 * (row.priceMedian + priceQ25);
        } else {
          lo = priceQ25;
          hi = priceQ75;
        }
        directionalCorridorRange = [Math.min(lo, hi), Math.max(lo, hi)];
      }

      return {
        ...row,
        day,
        dailyReturn,
        cumulativeReturn,
        returnQ10,
        returnQ90,
        priceQ02,
        priceQ98,
        ...(priceQ25 !== undefined ? { priceQ25, priceQ75, priceConvictionRange } : {}),
        ...(directionalCorridorRange !== undefined ? { directionalCorridorRange } : {}),
      };
    }));
  }

  const values: number[] = [];
  const focusedValues: number[] = [];
  for (const row of rows) {
    // Invalid observations create gaps; never invent zeroes or repair crossed quantiles.
    for (const key of ['price', 'priceMedian', 'priceQ10', 'priceQ90'] as const) {
      if (finite(row[key])) {
        values.push(row[key]);
        if (key === 'price' || key === 'priceMedian') focusedValues.push(row[key]);
      } else if (key in row) row[key] = null;
    }
    if (Array.isArray(row.directionalCorridorRange) && row.directionalCorridorRange.length === 2) {
      const [lo, hi] = row.directionalCorridorRange;
      if (finite(lo)) focusedValues.push(lo);
      if (finite(hi)) focusedValues.push(hi);
    }
    if (finite(row.priceQ10) && finite(row.priceQ90) && row.priceQ10 <= row.priceQ90) row.priceRange = [row.priceQ10, row.priceQ90];
  }
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;
  const padding = Math.max((max - min) * .06, Math.abs(max) * .001, .001);
  const fMin = focusedValues.length ? Math.min(...focusedValues) : min;
  const fMax = focusedValues.length ? Math.max(...focusedValues) : max;
  const fPad = Math.max((fMax - fMin) * .06, Math.abs(fMax) * .001, .001);

  const horizonRow = hasForecast ? rows[rows.length - 1] ?? null : null;
  const t1Impulse = !degraded ? (forecast?.t1_impulse ?? forecast?.weekly_forecast?.t1_impulse ?? null) : null;
  const rawT1Return = !degraded ? (forecast?.t1_return ?? forecast?.weekly_forecast?.t1_return ?? prediction?.predicted_return_median) : null;
  const t1Return = finite(rawT1Return) ? rawT1Return : null;

  const rawWeeklyReturn = !degraded ? (forecast?.primary_forecast_return ?? forecast?.weekly_forecast?.expected_return ?? prediction?.weekly_return) : null;
  const rawWeeklyQ10 = !degraded ? (forecast?.primary_forecast_q10 ?? forecast?.weekly_forecast?.q10_return ?? prediction?.weekly_return_q10_calibrated) : null;
  const rawWeeklyQ90 = !degraded ? (forecast?.primary_forecast_q90 ?? forecast?.weekly_forecast?.q90_return ?? prediction?.weekly_return_q90_calibrated) : null;

  let corridorSummary: DirectionalCorridorBlock | null =
    backendCorridor && backendCorridor.mode === corridorMode
      ? backendCorridor
      : resolveEffective5DCorridor(forecast, tactical5d);
  if (corridorSummary && corridorSummary.mode !== corridorMode) {
    corridorSummary = null;
  }
  if (!corridorSummary && hasForecast && horizonRow?.directionalCorridorRange) {
    const [zLo, zHi] = horizonRow.directionalCorridorRange;
    const invPx = corridorMode === 'bull_target'
      ? (horizonRow.priceQ25 ?? null)
      : corridorMode === 'bear_target'
        ? (horizonRow.priceQ75 ?? null)
        : null;
    const toRet = (px: number | null) =>
      px !== null && finite(refPrice) && refPrice > 0 ? px / refPrice - 1 : null;
    corridorSummary = {
      mode: corridorMode,
      zone_low_price: zLo,
      zone_high_price: zHi,
      zone_low_return: toRet(zLo),
      zone_high_return: toRet(zHi),
      invalidation_price: invPx,
      invalidation_return: toRet(invPx),
      hold_low_price: horizonRow.priceQ25 ?? null,
      hold_high_price: horizonRow.priceQ75 ?? null,
      hold_low_return: toRet(horizonRow.priceQ25 ?? null),
      hold_high_return: toRet(horizonRow.priceQ75 ?? null),
    };
  }

  return {
    rows,
    domain: [min - padding, max + padding] as [number, number],
    focusedDomain: [fMin - fPad, fMax + fPad] as [number, number],
    lastDate: last?.date,
    lastPrice: last?.price ?? null,
    refPrice,
    historyCount: recent.length,
    hasForecast,
    aligned,
    degraded,
    horizonRow,
    corridorSummary,
    corridorMode,
    t1Impulse,
    t1Return,
    weeklyReturn: finite(rawWeeklyReturn) ? rawWeeklyReturn : null,
    weeklyQ10Return: finite(rawWeeklyQ10) ? rawWeeklyQ10 : null,
    weeklyQ90Return: finite(rawWeeklyQ90) ? rawWeeklyQ90 : null,
    direction: !degraded ? (forecast?.direction ?? null) : null,
  };
}
