import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { translate, type Locale, type TranslationKey } from '../i18n/translations';

export type ThemeId = 'obsidian' | 'forge' | 'slate' | 'paper';
export type { Locale, TranslationKey };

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

function readStoredTheme(): ThemeId {
  if (typeof window === 'undefined') return 'obsidian';
  try {
    return normalizeTheme(window.localStorage.getItem(THEME_STORAGE_KEY));
  } catch {
    return 'obsidian';
  }
}

function readStoredLocale(): Locale {
  if (typeof window === 'undefined') return 'en';
  try {
    return normalizeLocale(window.localStorage.getItem(LOCALE_STORAGE_KEY));
  } catch {
    return 'en';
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
  locale: Locale;
  setTheme: (next: ThemeId) => void;
  setLocale: (next: Locale) => void;
  t: (key: TranslationKey) => string;
}

const DEFAULT_VALUE: PreferencesContextValue = {
  theme: 'obsidian',
  locale: 'en',
  setTheme: () => {},
  setLocale: () => {},
  t: (key) => translate('en', key),
};

const PreferencesContext = createContext<PreferencesContextValue | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeId>(readStoredTheme);
  const [locale, setLocaleState] = useState<Locale>(readStoredLocale);

  useEffect(() => {
    applyThemeToDocument(theme);
  }, [theme]);

  useEffect(() => {
    applyLocaleToDocument(locale);
  }, [locale]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onStorage = (event: StorageEvent) => {
      if (event.key === THEME_STORAGE_KEY) {
        setThemeState(normalizeTheme(event.newValue));
      } else if (event.key === LOCALE_STORAGE_KEY) {
        setLocaleState(normalizeLocale(event.newValue));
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
    setLocaleState(next);
    applyLocaleToDocument(next);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(LOCALE_STORAGE_KEY, next);
      } catch {
        // Ignore storage quota/access errors.
      }
    }
  }, []);

  const t = useCallback((key: TranslationKey) => translate(locale, key), [locale]);

  const value = useMemo<PreferencesContextValue>(
    () => ({ theme, locale, setTheme, setLocale, t }),
    [theme, locale, setTheme, setLocale, t],
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function usePreferences(): PreferencesContextValue {
  const ctx = useContext(PreferencesContext);
  return ctx ?? DEFAULT_VALUE;
}
