import {
  createContext,
  startTransition,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { createLocaleFormatters, type LocaleFormatters } from '../i18n/format';
import {
  isLocaleLoaded,
  loadLocale,
  preloadLocale,
  subscribeLocaleLoad,
  translate,
  type Locale,
  type TranslationKey,
  type TranslationParams,
} from '../i18n/translations';

export type ThemeId = 'obsidian' | 'forge' | 'slate' | 'paper';
export type { Locale, TranslationKey, TranslationParams };

export const THEME_OPTIONS: ReadonlyArray<{ id: ThemeId; labelKey: TranslationKey; swatch: string }> = [
  { id: 'obsidian', labelKey: 'theme.obsidian', swatch: '#08090a' },
  { id: 'forge', labelKey: 'theme.forge', swatch: '#1a1711' },
  { id: 'slate', labelKey: 'theme.slate', swatch: '#131822' },
  { id: 'paper', labelKey: 'theme.paper', swatch: '#faf9f5' },
];

const THEME_STORAGE_KEY = 'cm.theme';
const LOCALE_STORAGE_KEY = 'cm.locale';
const VALID_THEMES = new Set<ThemeId>(['obsidian', 'forge', 'slate', 'paper']);

function normalizeTheme(value: unknown): ThemeId {
  return typeof value === 'string' && VALID_THEMES.has(value as ThemeId) ? (value as ThemeId) : 'obsidian';
}

function normalizeLocale(value: unknown): Locale {
  return value === 'tr' ? 'tr' : 'en';
}

export function detectInitialLocale(): Locale {
  if (typeof window === 'undefined') return 'en';
  try {
    const stored = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (stored === 'tr' || stored === 'en') return stored;
  } catch {
    // Ignore storage access errors and fall back to navigator language.
  }
  try {
    const langs = window.navigator?.languages?.length
      ? window.navigator.languages
      : [window.navigator?.language ?? 'en'];
    for (const lang of langs) {
      if (typeof lang === 'string' && lang.toLowerCase().startsWith('tr')) {
        return 'tr';
      }
      if (typeof lang === 'string' && lang.toLowerCase().startsWith('en')) {
        return 'en';
      }
    }
  } catch {
    // Default safely to English.
  }
  return 'en';
}

function readStoredTheme(): ThemeId {
  if (typeof window === 'undefined') return 'obsidian';
  try {
    return normalizeTheme(window.localStorage.getItem(THEME_STORAGE_KEY));
  } catch {
    return 'obsidian';
  }
}

function applyThemeToDocument(theme: ThemeId) {
  if (typeof document === 'undefined') return;
  document.documentElement.dataset.cmTheme = theme;
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = theme === 'paper' ? 'light' : 'dark';
  }
}

function applyLocaleToDocument(locale: Locale) {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = locale;
}

export interface PreferencesContextValue {
  theme: ThemeId;
  /** The user's requested locale (updates immediately on switch). */
  locale: Locale;
  /** The active locale whose catalog is currently loaded in memory. */
  readyLocale: Locale;
  isLocaleLoading: boolean;
  setTheme: (next: ThemeId) => void;
  setLocale: (next: Locale) => void;
  prefetchLocale: (next: Locale) => void;
  t: (key: TranslationKey, params?: TranslationParams) => string;
  fmt: LocaleFormatters;
}

const DEFAULT_FMT = createLocaleFormatters('en');

const DEFAULT_VALUE: PreferencesContextValue = {
  theme: 'obsidian',
  locale: 'en',
  readyLocale: 'en',
  isLocaleLoading: false,
  setTheme: () => {},
  setLocale: () => {},
  prefetchLocale: () => {},
  t: (key, params) => translate('en', key, params),
  fmt: DEFAULT_FMT,
};

const PreferencesContext = createContext<PreferencesContextValue | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeId>(readStoredTheme);
  const [locale, setLocaleState] = useState<Locale>(detectInitialLocale);
  const [catalogTick, setCatalogTick] = useState(0);

  useEffect(() => {
    applyThemeToDocument(theme);
  }, [theme]);

  useEffect(() => {
    applyLocaleToDocument(locale);
    if (!isLocaleLoaded(locale)) {
      let active = true;
      void loadLocale(locale)
        .then(() => {
          if (active) {
            startTransition(() => {
              setCatalogTick((v) => v + 1);
            });
          }
        })
        .catch(() => undefined);
      return () => {
        active = false;
      };
    }
    return undefined;
  }, [locale]);

  useEffect(() => {
    return subscribeLocaleLoad(() => {
      startTransition(() => {
        setCatalogTick((v) => v + 1);
      });
    });
  }, []);

  // Warm the inactive locale chunk during browser idle time so switching EN/TR feels instantaneous.
  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const other: Locale = locale === 'en' ? 'tr' : 'en';
    if (isLocaleLoaded(other)) return undefined;
    if (typeof window.requestIdleCallback === 'function') {
      const id = window.requestIdleCallback(() => preloadLocale(other), { timeout: 3000 });
      return () => window.cancelIdleCallback(id);
    }
    const timer = window.setTimeout(() => preloadLocale(other), 1800);
    return () => window.clearTimeout(timer);
  }, [locale]);

  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const onStorage = (event: StorageEvent) => {
      if (event.key === THEME_STORAGE_KEY) {
        setThemeState(normalizeTheme(event.newValue));
      } else if (event.key === LOCALE_STORAGE_KEY) {
        const next = normalizeLocale(event.newValue);
        if (isLocaleLoaded(next)) {
          setLocaleState(next);
        } else {
          void loadLocale(next)
            .then(() => {
              startTransition(() => setLocaleState(next));
            })
            .catch(() => undefined);
        }
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const setTheme = useCallback((next: ThemeId) => {
    setThemeState(next);
    applyThemeToDocument(next);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        // Ignore storage quota/access errors.
      }
    }
  }, []);

  const setLocale = useCallback((next: Locale) => {
    applyLocaleToDocument(next);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(LOCALE_STORAGE_KEY, next);
      } catch {
        // Ignore storage quota/access errors.
      }
    }
    if (isLocaleLoaded(next)) {
      startTransition(() => {
        setLocaleState(next);
      });
      return;
    }
    setLocaleState(next);
    void loadLocale(next)
      .then(() => {
        startTransition(() => {
          setCatalogTick((v) => v + 1);
        });
      })
      .catch(() => undefined);
  }, []);

  const prefetchLocale = useCallback((next: Locale) => {
    preloadLocale(next);
  }, []);

  // eslint-disable-next-line react-hooks/exhaustive-deps -- catalogTick invalidates when a lazy chunk registers
  const loaded = useMemo(() => isLocaleLoaded(locale), [locale, catalogTick]);
  const readyLocale: Locale = loaded ? locale : 'en';

  const t = useCallback(
    (key: TranslationKey, params?: TranslationParams) => translate(readyLocale, key, params),
    [readyLocale],
  );

  const fmt = useMemo(() => createLocaleFormatters(readyLocale), [readyLocale]);

  const value = useMemo<PreferencesContextValue>(
    () => ({
      theme,
      locale,
      readyLocale,
      isLocaleLoading: !loaded,
      setTheme,
      setLocale,
      prefetchLocale,
      t,
      fmt,
    }),
    [theme, locale, readyLocale, loaded, setTheme, setLocale, prefetchLocale, t, fmt],
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function usePreferences(): PreferencesContextValue {
  const ctx = useContext(PreferencesContext);
  return ctx ?? DEFAULT_VALUE;
}
