import { useState } from 'react';
import { Sparkles } from 'lucide-react';
import {
  CUPRUM_MOOD_ORDER,
  CUPRUM_STATES,
  type CuprumMoodKey,
} from '../preview-data';

export function CatalystCuprumPreview() {
  const [mood, setMood] = useState<CuprumMoodKey>('bull');
  const [showCuprum, setShowCuprum] = useState(true);
  const active = CUPRUM_STATES[mood];

  return (
    <div className="cm-stage-frame">
      <div className="cm-stage-frame__head">
        <div className="cm-stage-frame__title">
          <span className="cm-micro-label">Catalyst Radar v2 · Decoupled Layer</span>
          <h3>IFM K2-Horizon-375B → OpenRouter → FinBERT</h3>
        </div>
        <span className="cm-fixture-label">Illustrative preview</span>
      </div>

      <div className="cm-wire-toolbar">
        <div className="cm-hairline-tabs cm-hairline-tabs--inline" role="tablist" aria-label="Catalyst wire regime">
          {CUPRUM_MOOD_ORDER.map(key => {
            const item = CUPRUM_STATES[key];
            const isSelected = key === mood;
            return (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={isSelected}
                className={`cm-hairline-tab${isSelected ? ' is-active' : ''}`}
                onClick={() => setMood(key)}
              >
                {item.toneLabel === 'BULLISH' ? 'Tight Supply' : item.toneLabel === 'BALANCED' ? 'Crosswinds' : 'Builds'}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          className={`cm-ask-cuprum-btn${showCuprum ? ' is-open' : ''}`}
          aria-pressed={showCuprum}
          onClick={() => setShowCuprum(prev => !prev)}
        >
          <Sparkles size={13} aria-hidden="true" />
          <span>Ask Cuprum</span>
        </button>
      </div>

      {/* Quartr-style borderless 1px hairline catalyst wire */}
      <ul className="cm-wire-list" aria-label="Illustrative catalyst wire">
        {CUPRUM_MOOD_ORDER.map(key => {
          const item = CUPRUM_STATES[key];
          const selected = key === mood;
          const dotClass =
            item.toneTone === 'positive'
              ? 'is-pos'
              : item.toneTone === 'negative'
                ? 'is-neg'
                : 'is-neu';
          return (
            <li key={key}>
              <button
                type="button"
                className={`cm-wire-row${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                onClick={() => setMood(key)}
              >
                <div className="cm-wire-row__meta">
                  <span className={`cm-wire-dot ${dotClass}`} aria-hidden="true" />
                  <span className="cm-mono">{item.eventType}</span>
                  <span className="cm-wire-row__sep" aria-hidden="true">·</span>
                  <span className="cm-mono">{item.toneLabel}</span>
                  <span className="cm-wire-row__score cm-tabular">{item.finalScore}</span>
                </div>
                <p className="cm-wire-row__headline">{item.headline}</p>
              </button>
            </li>
          );
        })}
      </ul>

      <div className="cm-wire-detail">
        <div className="cm-tone-row">
          <span className="cm-micro-label">Tone scoring</span>
          <span className="cm-mono cm-tabular">
            Pos {Math.round(active.finbert.pos * 100)}% · Neu {Math.round(active.finbert.neu * 100)}% · Neg {Math.round(active.finbert.neg * 100)}%
          </span>
        </div>
        <div className="cm-tone-strip" aria-label="FinBERT tone distribution">
          <span className="cm-tone-strip__pos" style={{ width: `${Math.round(active.finbert.pos * 100)}%` }} />
          <span className="cm-tone-strip__neu" style={{ width: `${Math.round(active.finbert.neu * 100)}%` }} />
          <span className="cm-tone-strip__neg" style={{ width: `${Math.round(active.finbert.neg * 100)}%` }} />
        </div>
        <div className="cm-rationale-line">
          <span className="cm-micro-label">LLM rationale</span>
          <p>{active.rationale}</p>
        </div>
      </div>

      {showCuprum ? (
        <div className="cm-cuprum-dock-preview" role="region" aria-label="Cuprum companion preview">
          <picture className="cm-cuprum-dock-preview__img">
            <source srcSet={`/assets/cuprum/${active.assetStem}.webp`} type="image/webp" />
            <img
              src={`/assets/cuprum/${active.assetStem}.png`}
              alt={`Cuprum in ${active.label} state`}
              width={48}
              height={48}
              loading="lazy"
              decoding="async"
            />
          </picture>
          <div>
            <span className="cm-micro-label cm-cuprum-dock-preview__label">
              Cuprum · {active.label}
            </span>
            <p>{active.cuprumLine}</p>
          </div>
        </div>
      ) : null}

      <p className="cm-stage-frame__note">
        Post-model layer only — sentiment informs risk commentary and never enters TFT neural weights.
      </p>
    </div>
  );
}
