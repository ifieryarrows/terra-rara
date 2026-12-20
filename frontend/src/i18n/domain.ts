import { hasTranslationKey, translate, type Locale, type TranslationKey } from './translations';

type Translator = (key: TranslationKey, params?: Record<string, string | number>) => string;

export function localizeStance(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `stance.${value.trim().toUpperCase().replace(/\s+/g, '_')}`;
  return hasTranslationKey(key) ? t(key) : value.replace(/_/g, ' ');
}

export function localizeSentimentLabel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return t('sentiment.neutral');
  const norm = value.trim().toLowerCase();
  if (norm === 'bullish') return t('sentiment.bullish');
  if (norm === 'bearish') return t('sentiment.bearish');
  if (norm === 'neutral') return t('sentiment.neutral');
  return value;
}

export function localizeValuationRegime(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return t('valuation.FAIR_VALUE');
  const key = `valuation.${value.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : value.replace(/_/g, ' ');
}

export function localizeRiskLevel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `risk.${value.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : value;
}

export function localizeConvictionLabel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `conviction.${value.trim().toUpperCase().replace(/\s+/g, '_')}`;
  return hasTranslationKey(key) ? t(key) : value;
}

export function localizeDriverCategory(
  category: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!category) return '';
  const key = `driverCat.${category}`;
  return hasTranslationKey(key) ? t(key) : category;
}

export function localizePillarLabel(
  pillarKey: string | null | undefined,
  fallback: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
  short = false,
): string {
  if (pillarKey) {
    const key = short ? `pillar.${pillarKey}.short` : `pillar.${pillarKey}`;
    if (hasTranslationKey(key)) return t(key);
  }
  return fallback || (pillarKey ? pillarKey.replace(/_/g, ' ') : '—');
}

export function localizeEventType(
  raw: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!raw) return '—';
  const norm = raw.trim().toLowerCase();
  const key = `event.${norm}`;
  if (hasTranslationKey(key)) return t(key);
  return norm
    .split('_')
    .map((word) => (word.length ? word[0].toLocaleUpperCase(locale === 'tr' ? 'tr-TR' : 'en-US') + word.slice(1) : ''))
    .join(' ');
}

export function localizeHeadlineRegime(
  raw: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!raw) return '';
  const key = `catalyst.regime.${raw.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : raw.replace(/_/g, ' ');
}

export function localizeHeatmapGroup(
  name: string,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (locale === 'en') return name;
  const key = `hmGroup.${name}`;
  return hasTranslationKey(key) ? t(key) : name;
}

export function localizeSystemStatus(
  status: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!status) return '—';
  const norm = status.trim().toLowerCase();
  const key = `system.status.${norm}`;
  return hasTranslationKey(key) ? t(key) : status;
}

export function localizeHorizonLabel(
  raw: string | null | undefined,
  locale: Locale,
): string {
  if (!raw) return '';
  if (locale === 'en') return raw;
  const norm = raw.trim().toLowerCase();
  if (norm === '5-day cumulative log return (primary)') return '5 günlük birikimli log getiri (birincil)';
  if (norm === '5d' || norm === '5-day') return '5G';
  if (norm === '1 month (20d)') return '1 Ay (20G)';
  if (norm === '1 quarter (60d)') return '1 Çeyrek (60G)';
  if (norm === '6 months (120d)') return '6 Ay (120G)';
  return raw;
}

export function localizeRecentBasis(basis: string | null | undefined, locale: Locale, t: Translator): string {
  const raw = basis?.trim();
  if (!raw) return t('focus.basis5');
  if (locale === 'en') return raw;
  const match = raw.match(/^(\d+)\s+sessions?$/i);
  if (match) return t('focus.basisN', { n: match[1] });
  return raw;
}

const KNOWN_EXPLAIN_NOTES_RE = /Model focus only: variable-selection \(VSN\) weights/i;

export function localizeExplainNotes(
  notes: string | null | undefined,
  locale: Locale,
  t: Translator,
): string {
  if (!notes) return '';
  if (locale === 'tr' && KNOWN_EXPLAIN_NOTES_RE.test(notes)) {
    return t('focus.notesDefault');
  }
  return notes;
}

export function localizeLongTermMessage(
  msg: string | null | undefined,
  locale: Locale,
  t: Translator,
): string {
  if (!msg) return t('lt.emptyDesc');
  if (locale === 'tr') {
    if (/No long-term outlook snapshot available yet/i.test(msg)) return t('lt.unavailableDefault');
    if (/temporarily unavailable/i.test(msg)) return t('lt.unavailableTemp');
  }
  return msg;
}

export function localizeExhaustionMessage(
  msg: string | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!msg) return null;
  if (locale === 'tr' && /Supply-disruption headlines are crowded/i.test(msg)) {
    return t('catalyst.msg.exhaustion');
  }
  return msg;
}

export function localizeConeWarningMessage(
  msg: string | null | undefined,
  dominant: { event_type?: string | null; label?: string | null; distinct_sources?: number | null } | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!msg) return null;
  if (locale === 'en') return msg;

  if (/Supply-disruption headlines are crowded/i.test(msg)) {
    return t('catalyst.msg.exhaustion');
  }
  if (/Unusual cross-publisher burst/i.test(msg)) {
    return t('catalyst.msg.narrativeShift');
  }
  const hasWhipsaw = /crowded-headline exhaustion|two-way whipsaw/i.test(msg);
  const corrobMatch = msg.match(/Active\s+(.+?)\s+catalyst corroborated across\s+(\d+)\s+sources/i);
  if (corrobMatch) {
    const label = dominant?.event_type
      ? localizeEventType(dominant.event_type, locale, t).toLocaleLowerCase('tr-TR')
      : corrobMatch[1];
    const sources = dominant?.distinct_sources ?? corrobMatch[2];
    const base = t('catalyst.msg.corroborated', { label, sources });
    return hasWhipsaw ? `${base} ${t('catalyst.msg.whipsawSuffix')}` : base;
  }
  return msg;
}

export function localizeVerdict(verdict: string | null | undefined, locale: Locale): string {
  if (!verdict) return '—';
  if (locale === 'en') return verdict;
  const upper = verdict.trim().toUpperCase();
  if (upper === 'PASS' || upper === 'PASSED') return 'GEÇTİ';
  if (upper === 'FAIL' || upper === 'FAILED') return 'BAŞARISIZ';
  if (upper === 'KEEP_CHAMPION') return 'ŞAMPİYON KORUNDU';
  if (upper === 'PROMOTE_CHALLENGER' || upper === 'PROMOTE') return 'ADAY YÜKSELTİLDİ';
  if (upper === 'REJECT' || upper === 'REJECTED') return 'REDDEDİLDİ';
  if (upper === 'STRONG' || upper === 'STRONG_PASS') return 'GÜÇLÜ GEÇTİ';
  if (upper === 'WARN' || upper === 'WARNING') return 'UYARI';
  if (upper === 'INCONCLUSIVE') return 'SONUÇSUZ';
  return verdict;
}

export function localizeGateNote(note: string, locale: Locale): string {
  if (locale === 'en') return note;
  const missingMatch = note.match(/^Missing(?:\/invalid)?\s+([a-z0-9_]+)$/i);
  if (missingMatch) return `Eksik / geçersiz metrik: ${missingMatch[1]}`;
  const outsideMatch = note.match(/^WeeklyPI80=([0-9.-]+)\s+outside\s+\[([0-9.-]+),\s*([0-9.-]+)\]$/i);
  if (outsideMatch) {
    return `Haftalık PI80 (${outsideMatch[1]}), [${outsideMatch[2]}, ${outsideMatch[3]}] aralığının dışında`;
  }
  const collapseMatch = note.match(/^WeeklyMagnitudeCollapse=([0-9.-]+)\s*<\s*([0-9.-]+)$/i);
  if (collapseMatch) return `Haftalık büyüklük çökmesi: ${collapseMatch[1]} < ${collapseMatch[2]}`;
  const signCollapse = note.match(/^WeeklySignCollapse=/i);
  if (signCollapse) return `Haftalık işaret çökmesi: ${note.replace(/^WeeklySignCollapse=/i, '')}`;
  const cmpMatch = note.match(/^(Weekly[A-Za-z0-9]+)=([0-9.-]+)\s*([<>])\s*([0-9.-]+)$/);
  if (cmpMatch) {
    return `${cmpMatch[1]}: ${cmpMatch[2]} ${cmpMatch[3]} ${cmpMatch[4]} eşiğini ihlal etti`;
  }
  return note;
}

export function localizeGaugeStatus(
  status: 'PASS' | 'WARN' | 'FAIL' | 'DIAG' | 'N/A',
  locale: Locale,
): string {
  if (locale === 'en') return status;
  if (status === 'PASS') return 'GEÇTİ';
  if (status === 'WARN') return 'UYARI';
  if (status === 'FAIL') return 'KALDI';
  if (status === 'DIAG') return 'TEŞHİS';
  return 'YOK';
}
