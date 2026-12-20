import { lazy, Suspense, useEffect, useRef } from 'react';
import { BrowserRouter, Routes, Route, Navigate, Link, useLocation, useNavigationType } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MotionConfig } from 'framer-motion';
import { LandingPage } from './features/landing/LandingPage';
import { RouteBoundary } from './components/ui/RouteBoundary';
import { BrandMark } from './components/ui/BrandMark';
import { TerraCursor } from './components/ui/TerraCursor';
import { LogoTransitionProvider } from './components/ui/LogoTransition';
import { CuprumProvider } from './contexts/CuprumContext';
import { PreferencesProvider, usePreferences } from './contexts/PreferencesContext';
import type { TranslationKey } from './i18n/translations';
import { useObservatoryInteractionAudio } from './utils/cosmicVision';
import { motionTokens } from './design/motion';
import { scrollToElement } from './design/scroll';
import { SpeedInsights } from '@vercel/speed-insights/react';
import './App.css';

const AppShell = lazy(() => import('./layouts/AppShell').then(m => ({ default: m.AppShell })));
const OverviewPage = lazy(() => import('./pages/OverviewPage').then(m => ({ default: m.OverviewPage })));
const ModelsPage = lazy(() => import('./pages/ModelsPage').then(m => ({ default: m.ModelsPage })));
const ValidationPage = lazy(() => import('./pages/ValidationPage').then(m => ({ default: m.ValidationPage })));
const SystemPage = lazy(() => import('./pages/SystemPage').then(m => ({ default: m.SystemPage })));

const queryClient = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } } });
const titleKeys: Record<string, TranslationKey> = {
  '/': 'route.title.landing',
  '/dashboard': 'route.title.dashboard',
  '/models': 'route.title.models',
  '/validation': 'route.title.validation',
  '/system': 'route.title.system',
};

const scrollPositions = new Map<string, number>();

function RouteLifecycle() {
  const { pathname, key, hash } = useLocation();
  const navigationType = useNavigationType();
  const { readyLocale, t } = usePreferences();
  const previousPathnameRef = useRef(pathname);

  useEffect(() => {
    document.title = t(titleKeys[pathname] ?? 'route.title.notFound');
    const descMeta = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (descMeta) {
      descMeta.content = t('route.desc.default');
    }
  }, [pathname, readyLocale, t]);

  useEffect(() => {
    let focused = false;
    let cancelScroll: () => void = () => undefined;
    const isNewPathname = previousPathnameRef.current !== pathname;
    previousPathnameRef.current = pathname;
    const focusMain = () => {
      const main = document.getElementById('main-content');
      if (isNewPathname && main && !focused) { main.focus({ preventScroll: true }); focused = true; }
      const anchor = hash ? document.getElementById(hash.slice(1)) : null;
      // A workspace section may arrive after its route shell and initial data.
      if (hash && !anchor) return false;
      if (anchor) cancelScroll = scrollToElement(anchor, Boolean(document.querySelector('.cm-logo-transition')));
      else window.scrollTo({ top: navigationType === 'POP' ? (scrollPositions.get(key) ?? 0) : 0, behavior: 'instant' });
      return Boolean(main) || pathname === '/';
    };
    let observer: MutationObserver | undefined;
    if (!focusMain()) {
      observer = new MutationObserver(() => { if (focusMain()) observer?.disconnect(); });
      observer.observe(document.getElementById('root') ?? document.body, { childList: true, subtree: true });
    }
    const stopWaiting = () => observer?.disconnect();
    const deadline = window.setTimeout(stopWaiting, 10000);
    window.addEventListener('wheel', stopWaiting, { passive: true, once: true });
    window.addEventListener('touchstart', stopWaiting, { passive: true, once: true });
    return () => {
      scrollPositions.set(key, window.scrollY);
      if (scrollPositions.size > 50) scrollPositions.delete(scrollPositions.keys().next().value!);
      observer?.disconnect();
      cancelScroll();
      window.clearTimeout(deadline);
      window.removeEventListener('wheel', stopWaiting);
      window.removeEventListener('touchstart', stopWaiting);
    };
  }, [pathname, key, hash, navigationType]);
  return null;
}

function LandingEntry() {
  const { search, hash } = useLocation();
  if (new URLSearchParams(search).has('symbol')) return <Navigate replace to={'/dashboard' + search + hash}/>;
  return <LandingPage/>;
}

function RouteLoading() {
  const { t } = usePreferences();
  return (
    <div className="cm-route-loading" role="status" aria-label={t('common.loadingWorkspace')} aria-busy="true">
      <BrandMark size={24} variant="small"/>
      <span className="sr-only">{t('common.loadingWorkspaceSr')}</span>
    </div>
  );
}

function NotFoundView() {
  const { t } = usePreferences();
  return (
    <main id="main-content" tabIndex={-1} className="cm-route-loading">
      <h1>{t('route.notFound.heading')}</h1>
      <Link to="/dashboard">{t('route.notFound.openDashboard')}</Link>
      <Link to="/">{t('route.notFound.explore')}</Link>
    </main>
  );
}

function OverviewAlias() {
  const { search, hash } = useLocation();
  return <Navigate to={'/dashboard' + search + hash} replace/>;
}

export function AppRoutes() {
  const { pathname } = useLocation();
  const isLanding = pathname === '/';
  return (
    <MotionConfig reducedMotion="user" transition={{ duration: motionTokens.ui, ease: motionTokens.ease }}>
      {isLanding && <TerraCursor/>}
      <RouteLifecycle/>
      <RouteBoundary resetKey={pathname}>
        <Suspense fallback={<RouteLoading/>}>
          <Routes>
            <Route path="/" element={<LandingEntry/>}/>
            <Route element={<AppShell/>}>
              <Route path="dashboard" element={<OverviewPage/>}/>
              <Route path="models" element={<ModelsPage/>}/>
              <Route path="validation" element={<ValidationPage/>}/>
              <Route path="system" element={<SystemPage/>}/>
            </Route>
            <Route path="overview" element={<OverviewAlias/>}/>
            <Route path="*" element={<NotFoundView/>}/>
          </Routes>
        </Suspense>
      </RouteBoundary>
    </MotionConfig>
  );
}

function ObservatoryAudio() {
  useObservatoryInteractionAudio();
  return null;
}

export default function App() {
  return (
    <PreferencesProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <LogoTransitionProvider>
            <CuprumProvider>
              <ObservatoryAudio/>
              <AppRoutes/>
              <SpeedInsights/>
            </CuprumProvider>
          </LogoTransitionProvider>
        </BrowserRouter>
      </QueryClientProvider>
    </PreferencesProvider>
  );
}
