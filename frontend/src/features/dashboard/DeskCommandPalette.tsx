import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Activity,
  Brain,
  CheckCircle,
  Compass,
  Globe,
  Languages,
  Layers,
  LayoutDashboard,
  Newspaper,
  Palette,
  RefreshCw,
  Search,
  Server,
  Sparkles,
  Table2,
  X,
} from 'lucide-react';
import clsx from 'clsx';
import { THEME_OPTIONS, usePreferences } from '../../contexts/PreferencesContext';
import type { DeskCommandDetail } from './deskCommands';

export interface PaletteAction {
  id: string;
  groupKey: 'cmdk.groupNav' | 'cmdk.groupTabs' | 'cmdk.groupTools' | 'cmdk.groupAppearance';
  label: string;
  hint?: string;
  keywords: string;
  icon: typeof LayoutDashboard;
  run: () => void;
}

export interface DeskCommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (path: string) => void;
  onDeskCommand: (command: DeskCommandDetail) => void;
  onToggleCuprum?: () => void;
}

export function DeskCommandPalette({
  open,
  onClose,
  onNavigate,
  onDeskCommand,
  onToggleCuprum,
}: DeskCommandPaletteProps) {
  const { theme, locale, setTheme, setLocale, t, fmt } = usePreferences();
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const backdropRef = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const shouldScrollActiveRef = useRef(false);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  const actions = useMemo<PaletteAction[]>(() => {
    const activeLabel = t('common.active');
    const list: PaletteAction[] = [
      { id: 'nav-desk', groupKey: 'cmdk.groupNav', label: t('cmdk.navDesk'), hint: '/dashboard', keywords: 'desk dashboard home copper overview masa', icon: LayoutDashboard, run: () => onNavigate('/dashboard') },
      { id: 'nav-models', groupKey: 'cmdk.groupNav', label: t('cmdk.navModels'), hint: '/models', keywords: 'models tft architecture quality gate modeller', icon: Brain, run: () => onNavigate('/models') },
      { id: 'nav-validation', groupKey: 'cmdk.groupNav', label: t('cmdk.navValidation'), hint: '/validation', keywords: 'validation backtest theta sharpe replay dogrulama doğrulama', icon: CheckCircle, run: () => onNavigate('/validation') },
      { id: 'nav-system', groupKey: 'cmdk.groupNav', label: t('cmdk.navSystem'), hint: '/system', keywords: 'system health pipeline database freshness sistem', icon: Server, run: () => onNavigate('/system') },
      { id: 'nav-changelog', groupKey: 'cmdk.groupNav', label: t('cmdk.changelog'), hint: '/system?view=changelog', keywords: 'changelog release notes updates surum notlari yenilikler sürüm', icon: Sparkles, run: () => onNavigate('/system?view=changelog') },
      { id: 'nav-landing', groupKey: 'cmdk.groupNav', label: t('cmdk.navLanding'), hint: '/', keywords: 'landing home terra rara about tanıtım tanitim', icon: Compass, run: () => onNavigate('/') },
      { id: 'tab-desk', groupKey: 'cmdk.groupTabs', label: t('cmdk.tabPrefix', { label: t('tab.desk') }), hint: t('cmdk.tabHintDesk'), keywords: '5d desk forecast tactical cone weekly brief masa 5g', icon: Activity, run: () => onDeskCommand({ type: 'tab', value: 'desk' }) },
      { id: 'tab-macro', groupKey: 'cmdk.groupTabs', label: t('cmdk.tabPrefix', { label: t('tab.macro') }), hint: t('cmdk.tabHintMacro'), keywords: 'fundamentals macro radar scorecard lme cot china 20d 60d 120d xai attention vsn temel', icon: Layers, run: () => onDeskCommand({ type: 'tab', value: 'macro' }) },
      { id: 'tab-news', groupKey: 'cmdk.groupTabs', label: t('cmdk.tabPrefix', { label: t('tab.news') }), hint: t('cmdk.tabHintNews'), keywords: 'news wire headlines sentiment catalyst finbert haber', icon: Newspaper, run: () => onDeskCommand({ type: 'tab', value: 'news' }) },
      { id: 'tab-map', groupKey: 'cmdk.groupTabs', label: t('cmdk.tabPrefix', { label: t('tab.map') }), hint: t('cmdk.tabHintMap'), keywords: 'heatmap map ecosystem copper miners equities harita', icon: Globe, run: () => onDeskCommand({ type: 'tab', value: 'map' }) },
      { id: 'win-30', groupKey: 'cmdk.groupTools', label: t('cmdk.win30'), hint: t('cmdk.closesHint', { n: fmt.int(30) }), keywords: 'chart 30d window range 30g grafik', icon: Activity, run: () => onDeskCommand({ type: 'window', value: 30 }) },
      { id: 'win-90', groupKey: 'cmdk.groupTools', label: t('cmdk.win90'), hint: t('cmdk.closesHint', { n: fmt.int(90) }), keywords: 'chart 90d window range 90g grafik', icon: Activity, run: () => onDeskCommand({ type: 'window', value: 90 }) },
      { id: 'win-180', groupKey: 'cmdk.groupTools', label: t('cmdk.win180'), hint: t('cmdk.closesHint', { n: fmt.int(180) }), keywords: 'chart 180d window range 180g grafik', icon: Activity, run: () => onDeskCommand({ type: 'window', value: 180 }) },
      { id: 'tool-data', groupKey: 'cmdk.groupTools', label: t('cmdk.chartData'), hint: t('cmdk.disclosureHint'), keywords: 'table data csv numbers export tablo veri', icon: Table2, run: () => onDeskCommand({ type: 'chart-data' }) },
      { id: 'tool-refresh', groupKey: 'cmdk.groupTools', label: t('cmdk.refresh'), hint: t('cmdk.refetchHint'), keywords: 'refresh sync reload telemetry yenile', icon: RefreshCw, run: () => onDeskCommand({ type: 'refresh' }) },
    ];
    if (onToggleCuprum) {
      list.push({
        id: 'tool-cuprum',
        groupKey: 'cmdk.groupTools',
        label: t('cmdk.toggleCuprum'),
        hint: t('cmdk.cuprumHint'),
        keywords: 'cuprum companion pet forge toggle assistant yoldaş yoldas',
        icon: Sparkles,
        run: onToggleCuprum,
      });
    }
    THEME_OPTIONS.forEach((opt) => {
      list.push({
        id: `theme-${opt.id}`,
        groupKey: 'cmdk.groupAppearance',
        label: `${t('header.themeMenu')}: ${t(opt.labelKey)}`,
        hint: theme === opt.id ? activeLabel : opt.id,
        keywords: `theme color mode dark light tema renk ${opt.id} ${t(opt.labelKey)}`,
        icon: Palette,
        run: () => setTheme(opt.id),
      });
    });
    list.push(
      {
        id: 'lang-en',
        groupKey: 'cmdk.groupAppearance',
        label: t('cmdk.switchEnglish'),
        hint: locale === 'en' ? activeLabel : 'EN',
        keywords: 'language english en dil ingilizce',
        icon: Languages,
        run: () => setLocale('en'),
      },
      {
        id: 'lang-tr',
        groupKey: 'cmdk.groupAppearance',
        label: t('cmdk.switchTurkish'),
        hint: locale === 'tr' ? activeLabel : 'TR',
        keywords: 'language turkish tr dil turkce türkçe',
        icon: Languages,
        run: () => setLocale('tr'),
      },
    );
    return list;
  }, [fmt, locale, onDeskCommand, onNavigate, onToggleCuprum, setLocale, setTheme, t, theme]);

  const filtered = useMemo(() => {
    const q = fmt.lower(query.trim());
    if (!q) return actions;
    return actions.filter((a) =>
      fmt.lower(`${a.label} ${a.hint ?? ''} ${t(a.groupKey)} ${a.keywords}`).includes(q),
    );
  }, [actions, fmt, query, t]);

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setQuery('');
    setActiveIndex(0);
    const raf = window.requestAnimationFrame(() => inputRef.current?.focus());
    return () => {
      window.cancelAnimationFrame(raf);
      prevFocusRef.current?.focus();
    };
  }, [open]);

  useEffect(() => {
    setActiveIndex(0);
    if (listRef.current) {
      listRef.current.scrollTop = 0;
    }
  }, [query]);

  useEffect(() => {
    if (!open || !shouldScrollActiveRef.current) return;
    shouldScrollActiveRef.current = false;
    const list = listRef.current;
    if (!list) return;
    if (activeIndex === 0) {
      list.scrollTop = 0;
      return;
    }
    const activeEl = itemRefs.current[activeIndex];
    if (!activeEl) return;
    const listRect = list.getBoundingClientRect();
    const itemRect = activeEl.getBoundingClientRect();
    if (listRect.height > 0 && itemRect.height > 0) {
      const pad = 6;
      if (itemRect.top < listRect.top + pad) {
        list.scrollTop = Math.max(0, list.scrollTop - (listRect.top + pad - itemRect.top));
      } else if (itemRect.bottom > listRect.bottom - pad) {
        list.scrollTop += itemRect.bottom - (listRect.bottom - pad);
      }
    } else if (typeof activeEl.scrollIntoView === 'function') {
      activeEl.scrollIntoView({ block: 'nearest' });
    }
  }, [activeIndex, filtered.length, open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key === 'Tab' && dialogRef.current) {
        const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])',
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
        return;
      }
      if (filtered.length === 0) return;
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        shouldScrollActiveRef.current = true;
        setActiveIndex((prev) => (prev + 1) % filtered.length);
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        shouldScrollActiveRef.current = true;
        setActiveIndex((prev) => (prev - 1 + filtered.length) % filtered.length);
      } else if (event.key === 'Enter') {
        const target = filtered[activeIndex];
        if (target) {
          event.preventDefault();
          onClose();
          target.run();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeIndex, filtered, onClose, open]);

  // Non-passive native wheel listener so preventDefault() reliably stops
  // scroll chaining at the command list boundaries and over the backdrop.
  useEffect(() => {
    if (!open) return;
    const backdrop = backdropRef.current;
    if (!backdrop) return;
    const onWheel = (event: WheelEvent) => {
      const list = listRef.current;
      if (!list || !list.contains(event.target as Node)) {
        event.preventDefault();
        return;
      }
      const atTop = event.deltaY < 0 && list.scrollTop <= 0;
      const atBottom = event.deltaY > 0 && list.scrollTop + list.clientHeight >= list.scrollHeight - 1;
      if (atTop || atBottom || list.scrollHeight <= list.clientHeight) {
        event.preventDefault();
      }
    };
    backdrop.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      backdrop.removeEventListener('wheel', onWheel);
    };
  }, [open]);

  if (!open || typeof document === 'undefined') return null;

  itemRefs.current.length = filtered.length;
  const activeAction = filtered[activeIndex];
  const activeOptionId = activeAction ? `${listId}-opt-${activeAction.id}` : undefined;

  const grouped: Array<{ groupKey: PaletteAction['groupKey']; items: Array<{ action: PaletteAction; flatIndex: number }> }> = [];
  filtered.forEach((action, flatIndex) => {
    let bucket = grouped.find((g) => g.groupKey === action.groupKey);
    if (!bucket) {
      bucket = { groupKey: action.groupKey, items: [] };
      grouped.push(bucket);
    }
    bucket.items.push({ action, flatIndex });
  });

  return createPortal(
    <div
      ref={backdropRef}
      className="cm-cmdk-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="cm-cmdk-dialog"
        role="dialog"
        aria-modal="true"
        aria-label={t('cmdk.ariaDialog')}
      >
        <div className="cm-cmdk-search">
          <Search size={16} aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-autocomplete="list"
            aria-controls={listId}
            aria-activedescendant={activeOptionId}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t('cmdk.placeholder')}
            aria-label={t('cmdk.ariaFilter')}
            autoComplete="off"
          />
          <button type="button" className="cm-cmdk-close" onClick={onClose} aria-label={t('cmdk.ariaClose')}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>

        <div id={listId} ref={listRef} className="cm-cmdk-list" role="listbox" aria-label={t('cmdk.ariaList')}>
          {filtered.length === 0 ? (
            <p className="cm-cmdk-empty">{t('cmdk.empty')}</p>
          ) : (
            grouped.map(({ groupKey, items }) => (
              <div key={groupKey} className="cm-cmdk-group">
                <div className="cm-cmdk-group-label">{t(groupKey)}</div>
                {items.map(({ action, flatIndex }) => {
                  const Icon = action.icon;
                  const isActive = flatIndex === activeIndex;
                  return (
                    <button
                      key={action.id}
                      id={`${listId}-opt-${action.id}`}
                      ref={(el) => {
                        itemRefs.current[flatIndex] = el;
                      }}
                      type="button"
                      role="option"
                      aria-selected={isActive}
                      className={clsx('cm-cmdk-item', isActive && 'is-active')}
                      onMouseMove={() => {
                        if (activeIndex !== flatIndex) {
                          shouldScrollActiveRef.current = false;
                          setActiveIndex(flatIndex);
                        }
                      }}
                      onClick={() => {
                        onClose();
                        action.run();
                      }}
                    >
                      <Icon size={15} aria-hidden="true" />
                      <span className="cm-cmdk-item__label">{action.label}</span>
                      {action.hint && <span className="cm-cmdk-item__hint cm-font-mono">{action.hint}</span>}
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>

        <div className="cm-cmdk-footer" aria-hidden="true">
          <span><kbd>↑↓</kbd> {t('cmdk.navigate')}</span>
          <span><kbd>↵</kbd> {t('cmdk.select')}</span>
          <span><kbd>Esc</kbd> {t('cmdk.close')}</span>
        </div>
      </div>
    </div>,
    document.body,
  );
}
