import {
  formatDurationSeconds,
  formatInt,
  formatNumber,
  formatPercent,
  formatTimestamp,
  formatTimestampUtc,
  isFiniteNumber,
  type Locale,
} from '../../i18n/format';
import { translate, type TranslationKey } from '../../i18n/translations';

export type EvidenceTone = 'good' | 'bad' | 'warn' | 'neutral' | 'copper' | 'forecast';

export const isFiniteNum = isFiniteNumber;

export const clamp01 = (v: number): number => Math.max(0, Math.min(1, v));

export const fmtPct = (v: unknown, digits = 2, locale: Locale = 'en'): string =>
  formatPercent(locale, v, digits);

export const fmtSignedPct = (v: unknown, digits = 2, locale: Locale = 'en'): string =>
  formatPercent(locale, v, digits, { signed: true });

export const fmtNum = (v: unknown, digits = 4, locale: Locale = 'en'): string =>
  formatNumber(locale, v, digits, { useGrouping: false });

export const fmtSignedNum = (v: unknown, digits = 4, locale: Locale = 'en'): string =>
  formatNumber(locale, v, digits, { signed: true, useGrouping: false });

export const fmtInt = (v: unknown, locale: Locale = 'en'): string =>
  formatInt(locale, v);

export const fmtSeconds = (s: unknown, locale: Locale = 'en'): string =>
  formatDurationSeconds(locale, s);

export const fmtTimestamp = (v?: string | null, locale: Locale = 'en'): string =>
  formatTimestamp(locale, v);

export const fmtTimestampUtc = (v?: string | null, locale: Locale = 'en'): string =>
  formatTimestampUtc(locale, v);

export const fmtIsoDate = (v?: string | null): string => {
  if (!v) return '—';
  const trimmed = v.trim();
  if (!trimmed) return '—';
  return trimmed.slice(0, 10);
};

export const fileBasename = (path?: string | null): string | null => {
  if (!path) return null;
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : path;
};

export const importanceMethodMeta = (
  method?: string | null,
  locale: Locale = 'en',
  t: (key: TranslationKey) => string = (k) => translate(locale, k),
): { label: string; description: string } => {
  if (method === 'vsn_encoder') {
    return {
      label: t('evidence.imp.vsn.label'),
      description: t('evidence.imp.vsn.desc'),
    };
  }
  if (method === 'mrmr') {
    return {
      label: t('evidence.imp.mrmr.label'),
      description: t('evidence.imp.mrmr.desc'),
    };
  }
  return {
    label: t('evidence.imp.default.label'),
    description: t('evidence.imp.default.desc'),
  };
};

export const LONG_TERM_HORIZON_ORDER = ['20D', '60D', '120D'] as const;

export const horizonWeeksText = (
  horizonKey: string,
  locale: Locale = 'en',
  t: (key: TranslationKey, p?: Record<string, string | number>) => string = (k, p) => translate(locale, k, p),
): string => {
  if (horizonKey === '20D') return t('lt.weeksShort', { w: 4 });
  if (horizonKey === '60D') return t('lt.weeksShort', { w: 12 });
  if (horizonKey === '120D') return t('lt.weeksShort', { w: 26 });
  return horizonKey;
};

export const horizonAnnualisationText = (horizonKey: string): string => {
  if (horizonKey === '20D') return '√12';
  if (horizonKey === '60D') return '√4';
  if (horizonKey === '120D') return '√2';
  return '';
};

export const orderHorizons = (keys: readonly string[]): string[] => {
  const rank = (k: string) => {
    const idx = LONG_TERM_HORIZON_ORDER.indexOf(k as (typeof LONG_TERM_HORIZON_ORDER)[number]);
    return idx === -1 ? 99 : idx;
  };
  return [...new Set(keys)].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
};
