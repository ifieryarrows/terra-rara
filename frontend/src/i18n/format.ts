import { getLocaleTag, type Locale } from './types';
export type { Locale };

const numberFormatCache = new Map<string, Intl.NumberFormat>();
const dateFormatCache = new Map<string, Intl.DateTimeFormat>();
const relativeFormatCache = new Map<string, Intl.RelativeTimeFormat>();
const pluralRulesCache = new Map<string, Intl.PluralRules>();

function getNumberFormatter(locale: Locale, options: Intl.NumberFormatOptions): Intl.NumberFormat {
  const tag = getLocaleTag(locale);
  const key = `${tag}|${options.style ?? ''}|${options.currency ?? ''}|${options.minimumFractionDigits ?? ''}|${options.maximumFractionDigits ?? ''}|${options.signDisplay ?? ''}|${options.useGrouping ?? ''}`;
  let fmt = numberFormatCache.get(key);
  if (!fmt) {
    fmt = new Intl.NumberFormat(tag, options);
    numberFormatCache.set(key, fmt);
  }
  return fmt;
}

function getDateFormatter(locale: Locale, options: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  const tag = getLocaleTag(locale);
  const key = `${tag}|${options.timeZone ?? ''}|${options.dateStyle ?? ''}|${options.timeStyle ?? ''}|${options.year ?? ''}|${options.month ?? ''}|${options.day ?? ''}|${options.hour ?? ''}|${options.minute ?? ''}|${options.hour12 ?? ''}`;
  let fmt = dateFormatCache.get(key);
  if (!fmt) {
    fmt = new Intl.DateTimeFormat(tag, options);
    dateFormatCache.set(key, fmt);
  }
  return fmt;
}

function getRelativeFormatter(locale: Locale, numeric: Intl.RelativeTimeFormatNumeric = 'auto'): Intl.RelativeTimeFormat {
  const tag = getLocaleTag(locale);
  const key = `${tag}|${numeric}`;
  let fmt = relativeFormatCache.get(key);
  if (!fmt) {
    fmt = new Intl.RelativeTimeFormat(tag, { numeric, style: 'short' });
    relativeFormatCache.set(key, fmt);
  }
  return fmt;
}

function getPluralRules(locale: Locale): Intl.PluralRules {
  const tag = getLocaleTag(locale);
  let rules = pluralRulesCache.get(tag);
  if (!rules) {
    rules = new Intl.PluralRules(tag);
    pluralRulesCache.set(tag, rules);
  }
  return rules;
}

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/** Turkish-safe uppercasing (`i` -> `İ`, `ı` -> `I` under `tr-TR`). */
export function localeUpper(value: string, locale: Locale): string {
  return value.toLocaleUpperCase(getLocaleTag(locale));
}

/** Turkish-safe lowercasing (`İ` -> `i`, `I` -> `ı` under `tr-TR`). */
export function localeLower(value: string, locale: Locale): string {
  return value.toLocaleLowerCase(getLocaleTag(locale));
}

export function formatInt(locale: Locale, value: unknown): string {
  if (!isFiniteNumber(value)) return '—';
  return getNumberFormatter(locale, { maximumFractionDigits: 0 }).format(Math.trunc(value));
}

export function formatNumber(
  locale: Locale,
  value: unknown,
  digits = 2,
  options?: { signed?: boolean; useGrouping?: boolean },
): string {
  if (!isFiniteNumber(value)) return '—';
  const threshold = 10 ** -(digits + 1);
  const normalized = Math.abs(value) < threshold ? 0 : value;
  const formatted = getNumberFormatter(locale, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    useGrouping: options?.useGrouping ?? true,
  }).format(normalized);
  if (options?.signed && normalized > 0) return `+${formatted}`;
  return formatted;
}

export function formatPrice(locale: Locale, value: unknown, digits = 2): string {
  if (!isFiniteNumber(value)) return '—';
  const num = getNumberFormatter(locale, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    useGrouping: true,
  }).format(value);
  return `$${num}`;
}

export function formatPercent(
  locale: Locale,
  value: unknown,
  digits = 2,
  options?: { signed?: boolean; isRatio?: boolean },
): string {
  if (!isFiniteNumber(value)) return '—';
  const isRatio = options?.isRatio ?? true;
  const pct = isRatio ? value * 100 : value;
  const threshold = 10 ** -(digits + 1);
  const normalized = Math.abs(pct) < threshold ? 0 : pct;
  const ratio = normalized / 100;
  const formatted = getNumberFormatter(locale, {
    style: 'percent',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(ratio);
  if (options?.signed && normalized > 0) return `+${formatted}`;
  return formatted;
}

export function formatMultiple(locale: Locale, value: unknown, digits = 2): string {
  if (!isFiniteNumber(value)) return '—';
  return `${formatNumber(locale, value, digits)}×`;
}

export function formatUtcDate(locale: Locale, iso: string, compact = false): string {
  const datePart = iso.slice(0, 10);
  const parsed = new Date(`${datePart}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return iso;
  return getDateFormatter(locale, {
    timeZone: 'UTC',
    month: 'short',
    day: 'numeric',
    ...(compact ? {} : { year: 'numeric' }),
  }).format(parsed);
}

export function formatLocalDate(
  locale: Locale,
  iso: string | null | undefined,
  options?: Intl.DateTimeFormatOptions,
): string {
  if (!iso) return '—';
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return '—';
  return getDateFormatter(
    locale,
    options ?? { month: 'short', day: 'numeric', year: 'numeric' },
  ).format(parsed);
}

export function formatTimestamp(locale: Locale, value: string | null | undefined): string {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return '—';
  return getDateFormatter(locale, { dateStyle: 'medium', timeStyle: 'short' }).format(parsed);
}

export function formatTimestampUtc(locale: Locale, value: string | null | undefined): string {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return '—';
  const dateStr = getDateFormatter(locale, {
    timeZone: 'UTC',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(parsed);
  const timeStr = parsed.toISOString().slice(11, 16);
  return `${dateStr} ${timeStr} UTC`;
}

export function formatDurationSeconds(locale: Locale, seconds: unknown): string {
  if (!isFiniteNumber(seconds) || seconds < 0) return '—';
  const whole = Math.floor(seconds);
  const sUnit = locale === 'tr' ? 'sn' : 's';
  const mUnit = locale === 'tr' ? 'dk' : 'm';
  const hUnit = locale === 'tr' ? 'sa' : 'h';
  if (whole < 60) return `${whole}${sUnit}`;
  if (whole < 3600) return `${Math.floor(whole / 60)}${mUnit} ${whole % 60}${sUnit}`;
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  return `${h}${hUnit} ${m}${mUnit}`;
}

export function formatRelativeTime(locale: Locale, iso: string | null, nowMs: number = Date.now()): string {
  if (!iso) return '';
  const ts = new Date(iso).getTime();
  if (Number.isNaN(ts)) return '';
  const diffMin = Math.round((nowMs - ts) / 60000);
  if (diffMin < 1) return locale === 'tr' ? 'şimdi' : 'just now';
  if (diffMin < 60) {
    return locale === 'tr'
      ? getRelativeFormatter(locale).format(-diffMin, 'minute')
      : `${diffMin}m ago`;
  }
  const diffH = Math.round(diffMin / 60);
  if (diffH < 24) {
    return locale === 'tr'
      ? getRelativeFormatter(locale).format(-diffH, 'hour')
      : `${diffH}h ago`;
  }
  const diffD = Math.round(diffH / 24);
  if (diffD < 7) {
    return locale === 'tr'
      ? getRelativeFormatter(locale).format(-diffD, 'day')
      : `${diffD}d ago`;
  }
  return formatLocalDate(locale, iso, { month: 'short', day: 'numeric' });
}

export function selectPlural(
  locale: Locale,
  count: number,
  forms: { one: string; other: string },
): string {
  return getPluralRules(locale).select(count) === 'one' ? forms.one : forms.other;
}

export interface LocaleFormatters {
  int: (value: unknown) => string;
  num: (value: unknown, digits?: number, options?: { signed?: boolean; useGrouping?: boolean }) => string;
  price: (value: unknown, digits?: number) => string;
  pct: (value: unknown, digits?: number, options?: { signed?: boolean; isRatio?: boolean }) => string;
  mult: (value: unknown, digits?: number) => string;
  utcDate: (iso: string, compact?: boolean) => string;
  localDate: (iso: string | null | undefined, options?: Intl.DateTimeFormatOptions) => string;
  timestamp: (value: string | null | undefined) => string;
  timestampUtc: (value: string | null | undefined) => string;
  duration: (seconds: unknown) => string;
  relativeTime: (iso: string | null, nowMs?: number) => string;
  upper: (value: string) => string;
  lower: (value: string) => string;
  plural: (count: number, forms: { one: string; other: string }) => string;
}

export function createLocaleFormatters(locale: Locale): LocaleFormatters {
  return {
    int: (v) => formatInt(locale, v),
    num: (v, digits, options) => formatNumber(locale, v, digits, options),
    price: (v, digits) => formatPrice(locale, v, digits),
    pct: (v, digits, options) => formatPercent(locale, v, digits, options),
    mult: (v, digits) => formatMultiple(locale, v, digits),
    utcDate: (iso, compact) => formatUtcDate(locale, iso, compact),
    localDate: (iso, options) => formatLocalDate(locale, iso, options),
    timestamp: (v) => formatTimestamp(locale, v),
    timestampUtc: (v) => formatTimestampUtc(locale, v),
    duration: (s) => formatDurationSeconds(locale, s),
    relativeTime: (iso, nowMs) => formatRelativeTime(locale, iso, nowMs),
    upper: (v) => localeUpper(v, locale),
    lower: (v) => localeLower(v, locale),
    plural: (count, forms) => selectPlural(locale, count, forms),
  };
}
