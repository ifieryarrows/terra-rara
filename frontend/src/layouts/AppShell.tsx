import { memo, useCallback, useContext, useEffect, useLayoutEffect, useState, lazy, Suspense } from 'react';
import { Outlet, NavLink, Link, useLocation, useNavigate } from 'react-router-dom';
import { QueryClientContext } from '@tanstack/react-query';
import {
  Brain,
  CheckCircle,
  LayoutDashboard,
  Search,
  Server,
  Sparkles,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { clsx } from 'clsx';
import { BrandMark } from '../components/ui/BrandMark';
import {
  CUPRUM_STORAGE_KEYS,
  CuprumProvider,
  useOptionalCuprumDockActions,
  useOptionalCuprumDockState,
  useOptionalCuprumFeedState,
} from '../contexts/CuprumContext';
import { usePreferences } from '../contexts/PreferencesContext';
import { playObservatoryChime, useObservatorySound } from '../utils/cosmicVision';
import { dispatchDeskCommand, type DeskCommandDetail, type DeskTabKey } from '../features/dashboard/deskCommands';
import '../design/workspace.css';
import '../design/workspace-v2.css';

const LazyCuprumCompanionPanel = lazy(() =>
  import('../components/CuprumCompanionPanel').then((m) => ({ default: m.CuprumCompanionPanel })),
);

const LazyDeskCommandPalette = lazy(() =>
  import('../features/dashboard/DeskCommandPalette').then((m) => ({ default: m.DeskCommandPalette })),
);

const navigation = [
  { to: '/dashboard', icon: LayoutDashboard, labelKey: 'nav.desk' as const },
  { to: '/models', icon: Brain, labelKey: 'nav.models' as const },
  { to: '/validation', icon: CheckCircle, labelKey: 'nav.validation' as const },
  { to: '/system', icon: Server, labelKey: 'nav.system' as const },
];

const routePrefetch: Record<string, () => Promise<unknown>> = {
  '/dashboard': () => import('../pages/OverviewPage'),
  '/models': () => import('../pages/ModelsPage'),
  '/validation': () => import('../pages/ValidationPage'),
  '/system': () => import('../pages/SystemPage'),
};

function prefetchRoute(path: string) {
  const load = routePrefetch[path];
  if (load) void load().catch(() => undefined);
}

function prefetchWorkspaceRoutes() {
  for (const path of Object.keys(routePrefetch)) prefetchRoute(path);
}

function WorkspacePageSkeleton() {
  const { t } = usePreferences();
  return (
    <div className="cm-workspace-page-skeleton" role="status" aria-busy="true" aria-label={t('common.loadingPage')}>
      <span className="sr-only">{t('common.loadingPageSr')}</span>
      <div className="cm-state-skeleton" aria-hidden="true"><span /><span /><span /></div>
    </div>
  );
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest('[contenteditable="true"]'));
}

function mapLegacyLensToTab(lens: string): DeskTabKey {
  if (lens === 'long-term' || lens === 'xai') return 'macro';
  if (lens === 'news') return 'news';
  if (lens === 'map') return 'map';
  return 'desk';
}

function resolveMoodDotClass(mood: string | null | undefined, regime: string | null | undefined): string {
  const normMood = (mood ?? '').toLowerCase();
  const normRegime = (regime ?? '').toUpperCase();
  if (normMood === 'molten_bull' || normRegime === 'BULLISH') return 'is-bull';
  if (normMood === 'patina_bear' || normRegime === 'BEARISH') return 'is-bear';
  if (normRegime === 'DEGRADED') return 'is-warn';
  return 'is-neutral';
}

const RailSoundButton = memo(function RailSoundButton() {
  const { t } = usePreferences();
  const [soundOn, toggleSound] = useObservatorySound();

  const handleToggleSound = () => {
    const next = !soundOn;
    toggleSound(next);
    if (next) void playObservatoryChime({ force: true, volume: 0.4 });
  };

  return (
    <button
      type="button"
      className={clsx('cm-rail-util', soundOn && 'is-active')}
      data-cm-click-sound="off"
      onClick={handleToggleSound}
      aria-pressed={soundOn}
      aria-label={soundOn ? t('nav.soundMuteAria') : t('nav.soundEnableAria')}
      title={soundOn ? t('nav.soundOnTitle') : t('nav.soundMutedTitle')}
    >
      {soundOn ? <Volume2 size={15} aria-hidden="true" /> : <VolumeX size={15} aria-hidden="true" />}
      <span className="cm-rail-util-label">{soundOn ? t('nav.sound') : t('nav.muted')}</span>
    </button>
  );
});

const RailNav = memo(function RailNav() {
  const { t } = usePreferences();
  return (
    <nav className="cm-rail-nav" aria-label={t('nav.workspaceAria')}>
      {navigation.map(({ to, icon: Icon, labelKey }) => (
        <NavLink
          to={to}
          key={to}
          end
          className="cm-rail-link"
          onMouseEnter={() => { prefetchRoute(to); }}
          onFocus={() => { prefetchRoute(to); }}
        >
          <Icon size={17} strokeWidth={1.7} aria-hidden="true" />
          <span className="cm-rail-label">{t(labelKey)}</span>
        </NavLink>
      ))}
    </nav>
  );
});

function AppShellContent() {
  const { t } = usePreferences();
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const isOverviewRoute = pathname === '/dashboard' || pathname === '/overview';
  const [paletteOpen, setPaletteOpen] = useState(false);
  const queryClient = useContext(QueryClientContext);
  const dockActions = useOptionalCuprumDockActions();
  const dockState = useOptionalCuprumDockState();
  const feed = useOptionalCuprumFeedState();

  // Default Cuprum to closed/minimized in the workspace when no user preference is saved.
  useLayoutEffect(() => {
    if (!dockActions || typeof window === 'undefined') return;
    let stored: string | null;
    try {
      stored = window.localStorage.getItem(CUPRUM_STORAGE_KEYS.minimized);
    } catch {
      stored = null;
    }
    if (stored === null) {
      dockActions.setMinimized(true, false);
    }
    // Run only once on shell mount so subsequent route/state changes keep user choice.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const idle = 'requestIdleCallback' in window
      ? window.requestIdleCallback(prefetchWorkspaceRoutes, { timeout: 2500 })
      : undefined;
    const timer = idle === undefined ? window.setTimeout(prefetchWorkspaceRoutes, 1600) : undefined;
    return () => {
      if (idle !== undefined) window.cancelIdleCallback(idle);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  // Global Cmd+K / Ctrl+K / `/` shortcut for DeskCommandPalette
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }
      if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !isEditableElement(event.target)) {
        event.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleOpenPalette = useCallback(() => setPaletteOpen(true), []);
  const handleClosePalette = useCallback(() => setPaletteOpen(false), []);

  const handleNavigate = useCallback((path: string) => {
    navigate(path);
  }, [navigate]);

  const handleDeskCommand = useCallback((command: DeskCommandDetail) => {
    if (command.type === 'refresh' && queryClient) {
      void queryClient.invalidateQueries();
    }
    if (command.type === 'tab' && !isOverviewRoute) {
      navigate(`/dashboard?tab=${command.value}`);
      return;
    }
    if (command.type === 'lens' && !isOverviewRoute) {
      navigate(`/dashboard?tab=${mapLegacyLensToTab(command.value)}`);
      return;
    }
    if ((command.type === 'window' || command.type === 'chart-data') && !isOverviewRoute) {
      navigate('/dashboard?tab=desk');
      window.setTimeout(() => {
        dispatchDeskCommand(command);
      }, 80);
      return;
    }
    dispatchDeskCommand(command);
  }, [isOverviewRoute, navigate, queryClient]);

  const handleToggleCuprum = useCallback(() => {
    if (!dockActions) return;
    if (dockState && !dockState.visible) {
      dockActions.setVisible(true);
      dockActions.setMinimized(false);
      return;
    }
    dockActions.toggleMinimized();
  }, [dockActions, dockState]);

  const cuprumOpen = Boolean(dockState && dockState.visible && !dockState.minimized);
  const moodDotClass = resolveMoodDotClass(
    feed?.commentary?.companion_state?.mood,
    feed?.regime,
  );

  return (
    <div className="cm-workspace cm-workspace--rail">
      <a className="cm-skip" href="#main-content">{t('nav.skip')}</a>

      <aside className="cm-rail" aria-label={t('nav.primaryAria')}>
        <Link
          to="/"
          className="cm-rail-brand"
          aria-label={t('nav.brandHomeAria')}
          title="CopperMind Terra Rara"
        >
          <BrandMark size={26} variant="primary" />
        </Link>

        <RailNav />

        <div className="cm-rail-utils">
          <button
            type="button"
            className={clsx('cm-rail-util cm-rail-util--cuprum', cuprumOpen && 'is-active')}
            onClick={handleToggleCuprum}
            aria-pressed={cuprumOpen}
            aria-label={t('nav.cuprumToggleAria')}
            title={cuprumOpen ? t('nav.cuprumCloseTitle') : t('nav.cuprumOpenTitle')}
          >
            <span className="cm-rail-cuprum-icon" aria-hidden="true">
              <Sparkles size={15} />
              <i className={clsx('cm-rail-mood-dot', moodDotClass)} />
            </span>
            <span className="cm-rail-util-label">{t('nav.cuprum')}</span>
          </button>

          <button
            type="button"
            className="cm-rail-util cm-rail-util--cmdk"
            onClick={handleOpenPalette}
            aria-label={t('nav.paletteAria')}
            title={t('nav.paletteTitle')}
          >
            <Search size={15} aria-hidden="true" />
            <kbd className="cm-rail-kbd">⌘K</kbd>
          </button>

          <RailSoundButton />
        </div>
      </aside>

      <div className="cm-workspace-stage">
        <main id="main-content" tabIndex={-1} className="cm-workspace-main">
          <Suspense fallback={<WorkspacePageSkeleton />}>
            <Outlet context={{ openPalette: handleOpenPalette }} />
          </Suspense>
        </main>

        <footer className="cm-workspace-footer">
          <span>{t('nav.footerMeta')}</span>
          <Link to="/">{t('nav.footerAbout')}</Link>
        </footer>
      </div>

      <Suspense fallback={null}>
        <LazyCuprumCompanionPanel hideMinimizedPill />
      </Suspense>

      {paletteOpen && (
        <Suspense fallback={null}>
          <LazyDeskCommandPalette
            open={paletteOpen}
            onClose={handleClosePalette}
            onNavigate={handleNavigate}
            onDeskCommand={handleDeskCommand}
            onToggleCuprum={dockActions ? handleToggleCuprum : undefined}
          />
        </Suspense>
      )}
    </div>
  );
}

export function AppShell() {
  return (
    <CuprumProvider>
      <AppShellContent />
    </CuprumProvider>
  );
}
