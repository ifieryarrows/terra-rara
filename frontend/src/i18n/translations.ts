import { EN_MESSAGES, type TranslationCatalog, type TranslationKey } from './locales/en';
import { loadCuprumLocale, registerCuprumTrPack } from './cuprumRegistry';
import type { Locale, TranslationParams } from './types';

export { loadCuprumLocale };
export type { Locale, TranslationCatalog, TranslationKey, TranslationParams };

const CATALOGS: Partial<Record<Locale, Partial<TranslationCatalog>>> = {
  en: EN_MESSAGES,
};

const IN_FLIGHT_LOADS = new Map<Locale, Promise<void>>();
const LISTENERS = new Set<() => void>();
let catalogVersion = 0;

function notifyListeners() {
  catalogVersion += 1;
  LISTENERS.forEach((listener) => listener());
}

export function getCatalogVersion(): number {
  return catalogVersion;
}

export function subscribeLocaleLoad(listener: () => void): () => void {
  LISTENERS.add(listener);
  return () => {
    LISTENERS.delete(listener);
  };
}

export function registerLocaleCatalog(locale: Locale, catalog: TranslationCatalog): void {
  if (CATALOGS[locale] === catalog) return;
  CATALOGS[locale] = catalog;
  notifyListeners();
}

export function isLocaleLoaded(locale: Locale): boolean {
  return locale === 'en' || Boolean(CATALOGS[locale]);
}

/**
 * Dynamically imports the requested locale catalog chunk once, caching the
 * result in memory so EN users never download Turkish copy.
 */
export function loadLocale(locale: Locale): Promise<void> {
  if (isLocaleLoaded(locale)) return Promise.resolve();
  const existing = IN_FLIGHT_LOADS.get(locale);
  if (existing) return existing;

  const task = (async () => {
    if (locale === 'tr') {
      const [trMod, cuprumMod] = await Promise.all([
        import('./locales/tr'),
        import('./locales/cuprum-tr'),
      ]);
      registerCuprumTrPack(cuprumMod.CUPRUM_TR_PACK);
      registerLocaleCatalog('tr', trMod.TR_MESSAGES);
    }
  })().finally(() => {
    IN_FLIGHT_LOADS.delete(locale);
  });

  IN_FLIGHT_LOADS.set(locale, task);
  return task;
}

export function preloadLocale(locale: Locale): void {
  if (isLocaleLoaded(locale)) return;
  void loadLocale(locale).catch(() => undefined);
}

const INTERPOLATION_RE = /\{(\w+)\}/g;

export function interpolate(template: string, params?: TranslationParams): string {
  if (!params) return template;
  return template.replace(INTERPOLATION_RE, (match, name: string) => {
    const value = params[name];
    return value === undefined ? match : String(value);
  });
}

export function translate(
  locale: Locale,
  key: TranslationKey,
  params?: TranslationParams,
): string {
  const dict = CATALOGS[locale];
  const raw = (dict && dict[key]) ?? EN_MESSAGES[key] ?? key;
  return params ? interpolate(raw, params) : raw;
}

export function hasTranslationKey(key: string): key is TranslationKey {
  return key in EN_MESSAGES;
}
