import {
  localizeConvictionLabel,
  localizeLongTermDriverLabel,
  localizePillarLabel,
  localizeScorecardMetricName,
} from '../../i18n/domain';
import type { Locale } from '../../i18n/translations';
import type { TranslationKey } from '../../i18n/locales/en';
import type {
  LongTermHorizonForecast,
  LongTermMacroPillar,
  LongTermMacroScorecard,
} from '../../types';

export interface StructuralTakeawayItem {
  id: string;
  text: string;
  lead?: string;
}

export interface StructuralTakeaways {
  tailwinds: StructuralTakeawayItem[];
  headwinds: StructuralTakeawayItem[];
}

type Translator = (k: TranslationKey, p?: Record<string, string | number>) => string;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function activeModelReturns(forecast: LongTermHorizonForecast): number[] {
  const c = forecast.components;
  const list: number[] = [];
  const push = (ret: number | null | undefined, weight: number | null | undefined) => {
    if (finite(ret) && finite(weight) && weight > 0.01) list.push(ret);
  };
  push(c.macro_ridge_return, c.macro_ridge_weight);
  push(c.theta_damped_return, c.theta_weight);
  push(c.tabm_quantile_return ?? c.mlp_plr_return, c.tabm_weight ?? c.mlp_weight);
  const treeWeight = c.tree_weight ?? c.lgbm_weight ?? 0;
  if (finite(c.catboost_return) && finite(c.lgbm_quantile_return ?? c.xgboost_return) && treeWeight > 0.01) {
    list.push(c.catboost_return);
    list.push((c.lgbm_quantile_return ?? c.xgboost_return) as number);
  } else {
    push(c.lgbm_quantile_return ?? c.xgboost_return ?? c.catboost_return, treeWeight);
  }
  push(c.sign_magnitude_return, c.sign_magnitude_weight);
  return list;
}

function joinPair(items: string[], locale: Locale): string {
  if (items.length === 0) return '';
  if (items.length === 1) return items[0];
  return locale === 'tr' ? `${items[0]} ve ${items[1]}` : `${items[0]} and ${items[1]}`;
}

/**
 * Build concise, low-number-clutter Structural Tailwinds & Headwinds for the
 * active Long-Term horizon (20D / 60D / 120D). Exact z-scores, returns, and
 * ratios remain in the right-hand tables for curious readers.
 */
export function buildStructuralTakeaways(
  forecast: LongTermHorizonForecast,
  scorecard: LongTermMacroScorecard | null | undefined,
  locale: Locale,
  t: Translator,
): StructuralTakeaways {
  const tailwinds: StructuralTakeawayItem[] = [];
  const headwinds: StructuralTakeawayItem[] = [];
  const isTr = locale === 'tr';

  const sortedDrivers = [...(forecast.key_drivers ?? [])].sort(
    (a, b) => Math.abs(b.contribution_return) - Math.abs(a.contribution_return),
  );
  const bullDrivers = sortedDrivers.filter((d) => d.direction === 'BULLISH');
  const bearDrivers = sortedDrivers.filter((d) => d.direction === 'BEARISH');

  if (bullDrivers.length > 0) {
    const names = bullDrivers
      .slice(0, 2)
      .map((d) => localizeLongTermDriverLabel(d.feature, d.label, locale));
    const joined = joinPair(names, locale);
    tailwinds.push({
      id: 'drivers-bull',
      lead: joined,
      text: isTr
        ? `${joined} bu vadede bakırı destekleyen ana yapısal ${names.length > 1 ? 'güçler' : 'güç'}.`
        : `${joined} ${names.length > 1 ? 'act' : 'acts'} as the main structural support in this horizon.`,
    });
    const topPillars = new Set(bullDrivers.slice(0, 2).map((d) => d.pillar));
    const extraBull = bullDrivers.slice(2).find((d) => d.pillar && !topPillars.has(d.pillar));
    if (extraBull) {
      const extraLabel = localizeLongTermDriverLabel(extraBull.feature, extraBull.label, locale);
      tailwinds.push({
        id: 'drivers-bull-extra',
        lead: extraLabel,
        text: isTr
          ? `${extraLabel} ek destek sinyali üretiyor.`
          : `${extraLabel} adds secondary upside support.`,
      });
    }
  }

  if (bearDrivers.length > 0) {
    const names = bearDrivers
      .slice(0, 2)
      .map((d) => localizeLongTermDriverLabel(d.feature, d.label, locale));
    const joined = joinPair(names, locale);
    headwinds.push({
      id: 'drivers-bear',
      lead: joined,
      text: isTr
        ? `${joined} fiyat üzerinde ana baskıyı oluşturuyor.`
        : `${joined} ${names.length > 1 ? 'are' : 'is'} the primary structural drag on this horizon.`,
    });
    const topPillars = new Set(bearDrivers.slice(0, 2).map((d) => d.pillar));
    const extraBear = bearDrivers.slice(2).find((d) => d.pillar && !topPillars.has(d.pillar));
    if (extraBear) {
      const extraLabel = localizeLongTermDriverLabel(extraBear.feature, extraBear.label, locale);
      headwinds.push({
        id: 'drivers-bear-extra',
        lead: extraLabel,
        text: isTr
          ? `${extraLabel} aşağı yönlü baskıyı pekiştiriyor.`
          : `${extraLabel} reinforces downside pressure from another pillar.`,
      });
    }
  }

  // Model committee consensus (single simple ratio like "3/3", no noisy decimals)
  const modelRets = activeModelReturns(forecast);
  if (modelRets.length >= 2) {
    const allBull = modelRets.every((r) => r > 0.002);
    const allBear = modelRets.every((r) => r < -0.002);
    const convText = localizeConvictionLabel(forecast.conviction_label, locale, t).toLocaleLowerCase(
      isTr ? 'tr-TR' : 'en-US',
    );
    if (allBull || allBear) {
      const n = modelRets.length;
      const ratio = `${n}/${n}`;
      const item: StructuralTakeawayItem = {
        id: 'committee-consensus',
        lead: ratio,
        text: isTr
          ? `Aktif ${n} modelin ${n}'ü de ${allBull ? 'yükseliş' : 'düşüş'} yönünde hemfikir (${convText} güven).`
          : `All ${n} of ${n} active models lean ${allBull ? 'higher' : 'lower'} (${convText} conviction).`,
      };
      if (allBull) tailwinds.push(item);
      else headwinds.push(item);
    } else {
      headwinds.push({
        id: 'committee-split',
        text: isTr
          ? 'Makro ve nöral modeller farklı yönlere baktığı için komite görüşü bölünmüş durumda.'
          : 'Macro and neural models point in different directions, keeping conviction muted.',
      });
    }
  }

  // 5-Pillar Macro Scorecard balance
  const pillars = Object.values(scorecard?.pillars ?? {}).filter(
    (p): p is LongTermMacroPillar => Boolean(p && finite(p.score_pct)),
  );
  if (pillars.length >= 3) {
    const bearPillars = pillars.filter((p) => p.stance === 'BEARISH');
    const bullPillars = pillars.filter((p) => p.stance === 'BULLISH');
    if (bearPillars.length >= 3) {
      const weakest = [...bearPillars]
        .sort((a, b) => a.score_pct - b.score_pct)
        .slice(0, 2)
        .map((p) => localizePillarLabel(p.key, p.label, locale, t, true));
      const ratio = `${bearPillars.length}/${pillars.length}`;
      headwinds.push({
        id: 'pillars-bear',
        lead: ratio,
        text: isTr
          ? `${pillars.length} makro sütunun ${bearPillars.length}'i zayıf bölgede; özellikle ${joinPair(weakest, locale)} baskı yapıyor.`
          : `${bearPillars.length} of ${pillars.length} macro pillars sit weak, led by ${joinPair(weakest, locale)}.`,
      });
    } else if (bullPillars.length >= 3) {
      const strongest = [...bullPillars]
        .sort((a, b) => b.score_pct - a.score_pct)
        .slice(0, 2)
        .map((p) => localizePillarLabel(p.key, p.label, locale, t, true));
      const ratio = `${bullPillars.length}/${pillars.length}`;
      tailwinds.push({
        id: 'pillars-bull',
        lead: ratio,
        text: isTr
          ? `${pillars.length} makro sütunun ${bullPillars.length}'i yapıcı bölgede; öne çıkanlar ${joinPair(strongest, locale)}.`
          : `${bullPillars.length} of ${pillars.length} macro pillars read constructive, led by ${joinPair(strongest, locale)}.`,
      });
    }
  }

  // Balanced fallback note when tailwinds are empty but at least one underlying metric is bullish
  if (tailwinds.length === 0 && pillars.length > 0) {
    const supportiveMetrics = pillars
      .flatMap((p) => p.metrics ?? [])
      .filter((m) => m.signal === 'BULLISH')
      .slice(0, 2)
      .map((m) => localizeScorecardMetricName(m.name, locale));
    if (supportiveMetrics.length > 0) {
      tailwinds.push({
        id: 'selective-metric-support',
        lead: joinPair(supportiveMetrics, locale),
        text: isTr
          ? `Genel tablo temkinli olsa da ${joinPair(supportiveMetrics, locale)} tarafında seçici destek sürüyor.`
          : `Despite the cautious backdrop, ${joinPair(supportiveMetrics, locale)} still offers selective support.`,
      });
    }
  }

  // Neutral / Hold-Zone plain-language context
  if (forecast.stance === 'NEUTRAL' && !forecast.signal_active && headwinds.length < 3) {
    headwinds.push({
      id: 'hold-zone-wait',
      text: isTr
        ? 'Olasılıklar dengeli dağıldığı için net yön yok; belirgin bir kırılım bekleniyor.'
        : 'Probabilities remain balanced with no clear edge; waiting for a decisive breakout.',
    });
  }

  return {
    tailwinds: tailwinds.slice(0, 3),
    headwinds: headwinds.slice(0, 3),
  };
}
