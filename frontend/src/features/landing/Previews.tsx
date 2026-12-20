import type { MotionValue } from 'framer-motion';
import { StructuralCommitteePreview } from './previews/StructuralCommitteePreview';
import { CatalystCuprumPreview } from './previews/CatalystCuprumPreview';
import { TacticalConePreview } from './previews/TacticalConePreview';
import './previews/previews.css';

export function MarketPreview(_props: { progress?: MotionValue<number> }) {
  return (
    <figure className="cm-preview cm-preview--v2">
      <StructuralCommitteePreview />
    </figure>
  );
}

export function NewsPreview(_props: { progress?: MotionValue<number> }) {
  return (
    <figure
      className="cm-preview cm-preview--v2"
      data-news-sequence="market-to-intelligence"
    >
      <CatalystCuprumPreview />
    </figure>
  );
}

export function ForecastPreview(_props: { progress?: MotionValue<number> }) {
  return (
    <figure className="cm-preview cm-preview--v2 cm-preview--forecast">
      <TacticalConePreview />
    </figure>
  );
}
