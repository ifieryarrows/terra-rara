import { useRef } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { motion, useScroll, useTransform, type MotionValue } from 'framer-motion';
import { usePreferences } from '../../contexts/PreferencesContext';
import { MarketPreview, NewsPreview, ForecastPreview } from './Previews';

const chaptersEn = [
  { id: 'market', number: '01', label: 'FUNDAMENTALS & MACRO', title: 'Start with the bigger picture.', text: 'Five physical and macro pillars—LME scarcity, China demand, USD, and cross-asset flow—anchor the structural cycle.', tags: ['5-Pillar Copper Radar', '20D / 60D / 120D Committee'], link: 'Explore fundamentals & macro', to: '/dashboard?tab=macro', Preview: MarketPreview },
  { id: 'news', number: '02', label: 'NEWS & CATALYSTS', title: 'See the signal behind the story.', text: 'Watch a headline become tone, impact and rationale.', tags: ['Tone scoring', 'LLM rationale', 'Cuprum brief'], link: 'Read news & catalysts', to: '/dashboard?tab=news', Preview: NewsPreview },
  { id: 'forecast', number: '03', label: '5D TACTICAL DESK', title: 'See the range. Keep the uncertainty.', text: 'See the forecast range alongside the last close.', tags: ['5D Asymmetric CQR', 'Tactical v8 · HAR-YZ'], link: 'Examine 5D desk', to: '/dashboard', Preview: ForecastPreview },
];
const chaptersTr = [
  { id: 'market', number: '01', label: 'TEMEL & MAKRO', title: 'Büyük resimle başla.', text: 'Beş fiziksel ve makro sütun — LME kıtlığı, Çin talebi, USD ve çapraz varlık akışı — yapısal döngüyü sabitler.', tags: ['5 Sütunlu Bakır Radarı', '20G / 60G / 120G Komitesi'], link: 'Temel & makroyu incele', to: '/dashboard?tab=macro', Preview: MarketPreview },
  { id: 'news', number: '02', label: 'HABER & KATALİZÖR', title: 'Hikâyenin arkasındaki sinyali gör.', text: 'Bir başlığın ton, etki ve gerekçeye dönüşümünü izle.', tags: ['Ton skorlama', 'LLM gerekçesi', 'Cuprum özeti'], link: 'Haberleri oku', to: '/dashboard?tab=news', Preview: NewsPreview },
  { id: 'forecast', number: '03', label: '5G TAKTİK MASA', title: 'Aralığı gör. Belirsizliği koru.', text: 'Son kapanışla birlikte tahmin aralığını net biçimde takip et.', tags: ['5G Asimetrik CQR', 'Tactical v8 · HAR-YZ'], link: '5G masayı aç', to: '/dashboard', Preview: ForecastPreview },
];

function StoryLayer({ progress, index, chapters }: { progress: MotionValue<number>; index: number; chapters: typeof chaptersEn }) {
  // Three viewport-height chapters: reading centers align at 0, .5 and 1.
  const stops = index === 0 ? [0, .18, .32, 1] : index === 1 ? [.18, .32, .68, .82] : [0, .68, .82, 1];
  const opacity = useTransform(progress, stops, index === 0 ? [1, 1, 0, 0] : index === 1 ? [0, 1, 1, 0] : [0, 0, 1, 1]);
  const local = useTransform(progress, index === 0 ? [0, .17] : index === 1 ? [.22, .5] : [.72, .97], [0, 1]);
  const y = useTransform(local, [0, 1], [18, 0]);
  const Preview = chapters[index].Preview;
  return <motion.div className="cm-story-layer" style={{ opacity, y }}><Preview progress={local}/></motion.div>;
}

function EnhancedStory({ chapters, tr }: { chapters: typeof chaptersEn; tr: boolean }) {
  const ref = useRef<HTMLElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end end'] });
  return <section ref={ref} className="cm-story cm-story--enhanced" aria-labelledby="story-heading">
    <div className="cm-story-copy"><h2 id="story-heading" className="sr-only">{tr ? 'Bağlantılı araştırma akışı' : 'A connected research workflow'}</h2>{chapters.map(chapter => <article id={chapter.id} className="cm-story-chapter" key={chapter.id}><ChapterCopy chapter={chapter}/></article>)}</div>
    <div className="cm-story-stage"><div className="cm-story-stage-inner"><nav className="cm-story-nav" aria-label={tr ? 'Araştırma bölümleri' : 'Research chapters'}>{chapters.map(chapter => <a key={chapter.id} href={`#${chapter.id}`}><span>{chapter.number}</span>{chapter.label.replace('THE ', '')}</a>)}</nav><div className="cm-story-visuals" aria-hidden="true">{chapters.map((chapter, i) => <StoryLayer progress={scrollYProgress} index={i} chapters={chapters} key={chapter.id}/>)}</div><div className="cm-story-track" aria-hidden="true"><motion.span style={{ scaleX: scrollYProgress }}/></div><span className="cm-story-footnote">{tr ? 'Örnek önizlemeler / tek bağlantılı araştırma akışı' : 'Illustrative previews / one connected research workflow'}</span></div></div>
  </section>;
}

function ChapterCopy({ chapter }: { chapter: typeof chaptersEn[number] }) {
  return <><p className="cm-eyebrow"><span>{chapter.number}</span> / {chapter.label}</p><h3 className="cm-display-serif">{chapter.title}</h3><p className="cm-story-description">{chapter.text}</p><ul className="cm-story-tags">{chapter.tags.map(tag => <li key={tag}>{tag}</li>)}</ul><Link to={chapter.to} className="cm-story-link">{chapter.link}<ArrowUpRight size={16} aria-hidden="true"/></Link></>;
}

export function ResearchStory({ enhanced }: { enhanced: boolean }) {
  const { locale } = usePreferences();
  const tr = locale === 'tr';
  const chapters = tr ? chaptersTr : chaptersEn;
  if (enhanced) return <EnhancedStory chapters={chapters} tr={tr}/>;
  return <section className="cm-story cm-story--static" aria-labelledby="story-heading"><h2 id="story-heading" className="sr-only">{tr ? 'Bağlantılı araştırma akışı' : 'A connected research workflow'}</h2>{chapters.map(chapter => <article id={chapter.id} className="cm-story-chapter" key={chapter.id}><div><ChapterCopy chapter={chapter}/></div><chapter.Preview/></article>)}</section>;
}
