import { useRef } from 'react';
import { Link } from 'react-router-dom';
import { ArrowDown, ArrowUpRight } from 'lucide-react';
import { motion, useScroll, useTransform } from 'framer-motion';
import { CopperSignal } from './CopperSignal';
import { BrandMark } from '../../components/ui/BrandMark';
import { EnterWorkspaceLink } from '../../components/ui/LogoTransition';
import { usePreferences } from '../../contexts/PreferencesContext';

function EnhancedSignal() {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end start'] });
  const y = useTransform(scrollYProgress, [0, 1], [0, 32]);
  const path = useTransform(scrollYProgress, [0, .55], [.28, 1]);
  return <div ref={ref} className="cm-hero-visual" data-cm-route-reveal="surface"><motion.div style={{ y }}><CopperSignal progress={path}/></motion.div></div>;
}

export function Hero({ enhanced }: { enhanced: boolean }) {
  const { t } = usePreferences();
  return <section className="cm-hero" aria-labelledby="hero-title">
    <div className="cm-hero-grid">
      <div className="cm-hero-heading">
        <p className="cm-eyebrow cm-brand-eyebrow" data-cm-route-reveal="copy"><BrandMark size={18} variant="small"/>{t('landing.eyebrow')}</p>
        <h1 id="hero-title" className="cm-display-serif" data-cm-route-reveal="copy">{t('landing.heroTitle1')}<br/><span>{t('landing.heroTitle2')}</span></h1>
        <p className="cm-hero-description" data-cm-route-reveal="copy">{t('landing.heroDesc')}</p>
        <div className="cm-hero-actions" data-cm-route-reveal="surface"><EnterWorkspaceLink className="cm-button">{t('landing.enterCta')} <ArrowUpRight size={17} aria-hidden="true"/></EnterWorkspaceLink><a href="#research" className="cm-discover">{t('landing.followSignal')} <ArrowDown size={16} aria-hidden="true"/></a></div>
        <nav className="cm-hero-capabilities" aria-label={t('landing.exploreNavAria')} data-cm-route-reveal="surface"><a href="#market">{t('landing.navMarket')}</a><a href="#news">{t('landing.navNews')}</a><a href="#forecast">{t('landing.navForecasts')}</a><Link to="/validation">{t('landing.navValidation')}</Link></nav>
      </div>
      {enhanced ? <EnhancedSignal/> : <div className="cm-hero-visual" data-cm-route-reveal="surface"><CopperSignal/></div>}
    </div>
  </section>;
}
