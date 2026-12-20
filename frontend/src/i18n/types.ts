export type Locale = 'en' | 'tr';

export type TranslationParamValue = string | number;
export type TranslationParams = Record<string, TranslationParamValue>;

export const LOCALE_TAGS: Record<Locale, string> = {
  en: 'en-US',
  tr: 'tr-TR',
};

export function getLocaleTag(locale: Locale): string {
  return LOCALE_TAGS[locale] ?? 'en-US';
}
