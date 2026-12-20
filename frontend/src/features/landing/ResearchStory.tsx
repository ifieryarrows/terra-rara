import { useRef } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { motion, useScroll, useTransform, type MotionValue } from 'framer-motion';
import { usePreferences } from '../../contexts/PreferencesContext';
import type { TranslationKey } from '../../i18n/locales/en';
import { MarketPreview, NewsPreview, ForecastPreview } from './Previews';

interface StoryChapterDef {
  id: string;
  number: string;
  labelKey: TranslationKey;
  titleKey: TranslationKey;
  textKey: TranslationKey;
  tagKeys: readonly TranslationKey[];
  linkKey: TranslationKey;
  to: string;
  Preview: typeof MarketPreview;
}

const CHAPTERS: readonly StoryChapterDef[] = [
  {
    id: 'market',
    number: '01',
    labelKey: 'landing.beat1.label',
    titleKey: 'landing.beat1.title',
    textKey: 'landing.beat1.text',
    tagKeys: ['landing.beat1.tag1', 'landing.beat1.tag2'],
    linkKey: 'landing.beat1.link',
    to: '/dashboard?tab=macro',
    Preview: MarketPreview,
  },
  {
    id: 'news',
    number: '02',
    labelKey: 'landing.beat2.label',
    titleKey: 'landing.beat2.title',
    textKey: 'landing.beat2.text',
    tagKeys: ['landing.beat2.tag1', 'landing.beat2.tag2', 'landing.beat2.tag3'],
    linkKey: 'landing.beat2.link',
    to: '/dashboard?tab=news',
    Preview: NewsPreview,
  },
  {
    id: 'forecast',
    number: '03',
    labelKey: 'landing.beat3.label',
    titleKey: 'landing.beat3.title',
    textKey: 'landing.beat3.text',
    tagKeys: ['landing.beat3.tag1', 'landing.beat3.tag2'],
    linkKey: 'landing.beat3.link',
    to: '/dashboard',
    Preview: ForecastPreview,
  },
];

function StoryLayer({ progress, index }: { progress: MotionValue<number>; index: number }) {
  // Three viewport-height chapters: reading centers align at 0, .5 and 1.
  const stops = index === 0 ? [0, .18, .32, 1] : index === 1 ? [.18, .32, .68, .82] : [0, .68, .82, 1];
  const opacity = useTransform(progress, stops, index === 0 ? [1, 1, 0, 0] : index === 1 ? [0, 1, 1, 0] : [0, 0, 1, 1]);
  const local = useTransform(progress, index === 0 ? [0, .17] : index === 1 ? [.22, .5] : [.72, .97], [0, 1]);
  const y = useTransform(local, [0, 1], [18, 0]);
  const Preview = CHAPTERS[index].Preview;
  return <motion.div className="cm-story-layer" style={{ opacity, y }}><Preview progress={local}/></motion.div>;
}

function EnhancedStory() {
  const { t } = usePreferences();
  const ref = useRef<HTMLElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end end'] });
  return <section ref={ref} className="cm-story cm-story--enhanced" aria-labelledby="story-heading">
    <div className="cm-story-copy"><h2 id="story-heading" className="sr-only">{t('landing.storyAria')}</h2>{CHAPTERS.map(chapter => <article id={chapter.id} className="cm-story-chapter" key={chapter.id}><ChapterCopy chapter={chapter}/></article>)}</div>
    <div className="cm-story-stage"><div className="cm-story-stage-inner"><nav className="cm-story-nav" aria-label={t('landing.chaptersAria')}>{CHAPTERS.map(chapter => <a key={chapter.id} href={`#${chapter.id}`}><span>{chapter.number}</span>{t(chapter.labelKey)}</a>)}</nav><div className="cm-story-visuals" aria-hidden="true">{CHAPTERS.map((chapter, i) => <StoryLayer progress={scrollYProgress} index={i} key={chapter.id}/>)}</div><div className="cm-story-track" aria-hidden="true"><motion.span style={{ scaleX: scrollYProgress }}/></div><span className="cm-story-footnote">{t('landing.storyFootnote')}</span></div></div>
  </section>;
}

function ChapterCopy({ chapter }: { chapter: StoryChapterDef }) {
  const { t } = usePreferences();
  return <><p className="cm-eyebrow"><span>{chapter.number}</span> / {t(chapter.labelKey)}</p><h3 className="cm-display-serif">{t(chapter.titleKey)}</h3><p className="cm-story-description">{t(chapter.textKey)}</p><ul className="cm-story-tags">{chapter.tagKeys.map(tagKey => <li key={tagKey}>{t(tagKey)}</li>)}</ul><Link to={chapter.to} className="cm-story-link">{t(chapter.linkKey)}<ArrowUpRight size={16} aria-hidden="true"/></Link></>;
}

export function ResearchStory({ enhanced }: { enhanced: boolean }) {
  const { t } = usePreferences();
  if (enhanced) return <EnhancedStory/>;
  return <section className="cm-story cm-story--static" aria-labelledby="story-heading"><h2 id="story-heading" className="sr-only">{t('landing.storyAria')}</h2>{CHAPTERS.map(chapter => <article id={chapter.id} className="cm-story-chapter" key={chapter.id}><div><ChapterCopy chapter={chapter}/></div><chapter.Preview/></article>)}</section>;
}
