import { lazy, Suspense, useEffect, useRef, type ReactNode } from 'react';
import { ArrowRight, ChartNoAxesCombined, Newspaper, ScanLine, ShieldCheck } from 'lucide-react';
import { motion, useMotionValue, useSpring, useTransform, type MotionValue } from 'framer-motion';
import { Hero } from './Hero';
import { BrandMark } from '../../components/ui/BrandMark';
import { EnterWorkspaceLink } from '../../components/ui/LogoTransition';
import { usePreferences } from '../../contexts/PreferencesContext';
import { ResearchStory } from './ResearchStory';
import { useExperiencePolicy } from './useExperiencePolicy';
import { CINEMATIC_ENTRY_FADE_FROM, CINEMATIC_ENTRY_TRIGGER, getCinematicEntryOpacity } from './cinematic-entry';
import './landing.css';

const CinematicLanding = lazy(() => import('./CinematicLanding').then(module => ({ default: module.CinematicLanding })));
const TerraAtmosphere = lazy(() => import('../../components/ui/TerraAtmosphere').then(module => ({ default: module.TerraAtmosphere })));

function EntryRevealLine({ progress, index, startAt = .06, step = .11, duration = .16, className = '', children }: { progress: MotionValue<number> | null; index: number; startAt?: number; step?: number; duration?: number; className?: string; children: ReactNode }) {
  const staticProgress = useMotionValue(1);
  const timeline = progress ?? staticProgress;
  const start = startAt + index * step;
  const textOpacity = useTransform(timeline, [Math.max(0, start - .02), start + duration * .78], [0, 1]);
  const textY = useTransform(timeline, [start, start + duration], [14, 0]);
  return <span className={`cm-enter-reveal-line ${className}`}>
    <motion.span className="cm-enter-reveal-text" style={progress ? { opacity: textOpacity, y: textY } : undefined}>{children}</motion.span>
  </span>;
}

function EntryCTAContent({ progress, revealProgress, animated, cinematic = false }: { progress: MotionValue<number> | null; revealProgress?: MotionValue<number>; animated: boolean; cinematic?: boolean }) {
  const { t } = usePreferences();
  const staticProgress = useMotionValue(1);
  const timeline = progress ?? staticProgress;
  const contentTimeline = revealProgress ?? timeline;
  const lineStart = cinematic ? .02 : .06;
  const lineStep = cinematic ? .09 : .11;
  const lineDuration = cinematic ? .20 : .16;
  const bridgeScale = useTransform(timeline, cinematic ? [CINEMATIC_ENTRY_FADE_FROM, .97] : [0, .22], [0, 1]);
  const actionOpacity = useTransform(contentTimeline, cinematic ? [.32, .56] : [.53, .73], [0, 1]);
  const actionY = useTransform(contentTimeline, cinematic ? [.32, .56] : [.53, .73], [18, 0]);
  const noteOpacity = useTransform(contentTimeline, cinematic ? [.48, .72] : [.68, .84], [0, 1]);
  const brandOpacity = useTransform(contentTimeline, [0, .14], [0, 1]);
  const brandY = useTransform(contentTimeline, [0, .14], [14, 0]);
  const lineProgress = animated ? contentTimeline : progress;
  return <>
    {animated && !cinematic ? <div className="cm-enter-bridge" aria-hidden="true"><motion.span style={{ scaleX: bridgeScale }}/></div> : null}
    <motion.div className="cm-enter-brand-mark" style={animated ? { opacity: brandOpacity, y: brandY } : undefined} aria-hidden="true"><BrandMark size={52} variant="primary"/></motion.div>
    <p className="cm-eyebrow"><EntryRevealLine progress={lineProgress} index={0} startAt={lineStart} step={lineStep} duration={lineDuration}>{t('landing.ctaEyebrow')}</EntryRevealLine></p>
    <h2 id="enter-title" className="cm-display-serif"><EntryRevealLine progress={lineProgress} index={1} startAt={lineStart} step={lineStep} duration={lineDuration}>{t('landing.ctaTitle1')}</EntryRevealLine><EntryRevealLine progress={lineProgress} index={2} startAt={lineStart} step={lineStep} duration={lineDuration}>{t('landing.ctaTitle2')}</EntryRevealLine></h2>
    <p className="cm-enter-lede"><EntryRevealLine progress={lineProgress} index={3} startAt={lineStart} step={lineStep} duration={lineDuration}>{t('landing.ctaLede')}</EntryRevealLine></p>
    <motion.div className="cm-enter-action" style={animated ? { opacity: actionOpacity, y: actionY } : undefined}><EnterWorkspaceLink className="cm-button">{t('landing.enterCta')} <ArrowRight size={19} aria-hidden="true"/></EnterWorkspaceLink></motion.div>
    <motion.span className="cm-enter-note" style={animated ? { opacity: noteOpacity } : undefined}>{t('landing.ctaNote')}</motion.span>
  </>;
}

const CINEMATIC_CTA_SPRING = { stiffness: 105, damping: 21, mass: .9 };

function CinematicEntryCTA({ progress, revealProgress }: { progress: MotionValue<number>; revealProgress: MotionValue<number> }) {
  const sectionRef = useRef<HTMLElement>(null);
  const targetOpacity = useTransform(progress, getCinematicEntryOpacity);
  const opacity = useSpring(targetOpacity, CINEMATIC_CTA_SPRING);
  const scrollY = useTransform(progress, [CINEMATIC_ENTRY_FADE_FROM, CINEMATIC_ENTRY_TRIGGER], [28, 0]);
  const revealY = useTransform(revealProgress, [0, 1], [12, 0]);
  const combinedY = useTransform([scrollY, revealY], ([sy, ry]: number[]) => sy + ry);
  const y = useSpring(combinedY, CINEMATIC_CTA_SPRING);
  const targetScale = useTransform(progress, [CINEMATIC_ENTRY_FADE_FROM, CINEMATIC_ENTRY_TRIGGER], [.968, 1]);
  const scale = useSpring(targetScale, CINEMATIC_CTA_SPRING);
  const visibility = useTransform(opacity, value => value > .004 ? 'visible' : 'hidden');
  const pointerEvents = useTransform(progress, value => value >= .905 ? 'auto' : 'none');
  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const sync = (value: string) => {
      el.classList.toggle('cm-cinematic-entry--active', value === 'visible');
    };
    sync(visibility.get());
    return visibility.on('change', sync);
  }, [visibility]);
  return <motion.section ref={sectionRef} className="cm-enter cm-enter--cinematic cm-cinematic-entry" aria-labelledby="enter-title" style={{ opacity, y, scale, visibility, pointerEvents }}><EntryCTAContent progress={progress} revealProgress={revealProgress} animated cinematic/></motion.section>;
}

function StaticEntryCTA() {
  return <section className="cm-enter" aria-labelledby="enter-title"><EntryCTAContent progress={null} animated={false}/></section>;
}

function StaticLanding() {
  const { t } = usePreferences();
  const caps = [
    { key: 'landing.cap1' as const, icon: ChartNoAxesCombined },
    { key: 'landing.cap2' as const, icon: Newspaper },
    { key: 'landing.cap3' as const, icon: ScanLine },
    { key: 'landing.cap4' as const, icon: ShieldCheck },
  ];
  return <>
    <Hero enhanced={false}/>
    <section id="research" className="cm-research-intro" aria-labelledby="research-title"><p className="cm-eyebrow">{t('landing.connectedEyebrow')}</p><h2 id="research-title" className="cm-display-serif">{t('landing.connectedTitle1')}<br/><span>{t('landing.connectedTitle2')}</span></h2><p>{t('landing.connectedDesc')}</p><div className="cm-capabilities">{caps.map(({ key, icon: Icon }, i) => <div key={key}><span className="cm-capability-index">0{i + 1}</span><Icon size={22} strokeWidth={1.4} aria-hidden="true"/><span>{t(key)}</span></div>)}</div></section>
    <ResearchStory enhanced={false}/>
    <StaticEntryCTA/>
  </>;
}

export function LandingPage() {
  const { enhanced, quality } = useExperiencePolicy();
  const { locale, readyLocale, setLocale, prefetchLocale, t } = usePreferences();
  const nextLocale = locale === 'tr' ? 'en' : 'tr';
  return <div className={`cm-landing cm-landing--quality-${quality}${enhanced ? ' cm-landing--cinematic' : ''}`}>
    {!enhanced ? <Suspense fallback={<div aria-hidden="true" style={{ position: 'fixed', inset: 0, zIndex: 0, pointerEvents: 'none', background: '#080e17' }}/>}><TerraAtmosphere className="cm-terra-atmosphere--landing-static"/></Suspense> : null}
    {!enhanced ? <button
      type="button"
      onClick={() => setLocale(nextLocale)}
      onMouseEnter={() => prefetchLocale(nextLocale)}
      onFocus={() => prefetchLocale(nextLocale)}
      aria-label={locale === 'tr' ? t('common.switchToEn') : t('common.switchToTr')}
      style={{
        position: 'fixed',
        top: '1rem',
        right: '1.1rem',
        zIndex: 80,
        padding: '0.28rem 0.62rem',
        borderRadius: '999px',
        border: '1px solid rgba(255,255,255,0.16)',
        background: 'rgba(10,12,16,0.62)',
        color: '#f3f4f6',
        fontSize: '0.68rem',
        fontWeight: 600,
        letterSpacing: '0.06em',
        backdropFilter: 'blur(8px)',
        cursor: 'pointer',
      }}
    >
      {readyLocale === 'tr' ? 'TR' : 'EN'}
    </button> : null}
    <a className="cm-skip" href="#main-content">{t('nav.skipContent')}</a>
    <main id="main-content" tabIndex={-1}>
      {enhanced ? <Suspense fallback={<StaticLanding/>}><CinematicLanding quality={quality === 'high' ? 'high' : 'balanced'} entry={(progress, revealProgress) => <CinematicEntryCTA progress={progress} revealProgress={revealProgress}/>}/></Suspense> : <StaticLanding/>}
    </main>
  </div>;
}
