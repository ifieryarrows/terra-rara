import { useState } from 'react';
import { Sparkles } from 'lucide-react';
import { usePreferences } from '../../../contexts/PreferencesContext';
import { localizeEventType } from '../../../i18n/domain';
import {
  CUPRUM_MOOD_ORDER,
  CUPRUM_STATES,
  type CuprumMoodKey,
} from '../preview-data';

const MOOD_TAB_KEYS = {
  bull: 'preview.cat.tabBull',
  neutral: 'preview.cat.tabNeutral',
  bear: 'preview.cat.tabBear',
} as const;

export function CatalystCuprumPreview() {
  const { readyLocale, t, fmt } = usePreferences();
  const [mood, setMood] = useState<CuprumMoodKey>('bull');
  const [showCuprum, setShowCuprum] = useState(true);
  const active = CUPRUM_STATES[mood];
  const activeLabel = t(`preview.cat.${mood}.label`);
  const activeRationale = t(`preview.cat.${mood}.rationale`);
  const activeLine = t(`preview.cat.${mood}.line`);

  return (
    <div className="cm-stage-frame">
      <div className="cm-stage-frame__head">
        <div className="cm-stage-frame__title">
          <span className="cm-micro-label">{t('preview.cat.kicker')}</span>
          <h3>IFM K2-Horizon-375B → OpenRouter → FinBERT</h3>
        </div>
        <span className="cm-fixture-label">{t('preview.illustrative')}</span>
      </div>

      <div className="cm-wire-toolbar">
        <div className="cm-hairline-tabs cm-hairline-tabs--inline" role="tablist" aria-label={t('preview.cat.regimeAria')}>
          {CUPRUM_MOOD_ORDER.map(key => {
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
                {t(MOOD_TAB_KEYS[key])}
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
          <span>{t('focus.askCuprum')}</span>
        </button>
      </div>

      {/* Quartr-style borderless 1px hairline catalyst wire */}
      <ul className="cm-wire-list" aria-label={t('preview.cat.wireAria')}>
        {CUPRUM_MOOD_ORDER.map(key => {
          const item = CUPRUM_STATES[key];
          const selected = key === mood;
          const dotClass =
            item.toneTone === 'positive'
              ? 'is-pos'
              : item.toneTone === 'negative'
                ? 'is-neg'
                : 'is-neu';
          const scoreVal = Number(item.finalScore.replace('−', '-'));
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
                  <span className="cm-mono">{localizeEventType(item.eventType, readyLocale, t)}</span>
                  <span className="cm-wire-row__sep" aria-hidden="true">·</span>
                  <span className="cm-mono">{t(`preview.cat.${key}.tone`)}</span>
                  <span className="cm-wire-row__score cm-tabular">
                    {Number.isFinite(scoreVal) ? fmt.num(scoreVal, 2, { signed: true }) : item.finalScore}
                  </span>
                </div>
                <p className="cm-wire-row__headline">{t(`preview.cat.${key}.headline`)}</p>
              </button>
            </li>
          );
        })}
      </ul>

      <div className="cm-wire-detail">
        <div className="cm-tone-row">
          <span className="cm-micro-label">{t('preview.cat.toneScoring')}</span>
          <span className="cm-mono cm-tabular">
            {t('preview.cat.pos')} {fmt.pct(active.finbert.pos, 0)} · {t('preview.cat.neu')} {fmt.pct(active.finbert.neu, 0)} · {t('preview.cat.neg')} {fmt.pct(active.finbert.neg, 0)}
          </span>
        </div>
        <div className="cm-tone-strip" aria-label={t('preview.cat.toneDistAria')}>
          <span className="cm-tone-strip__pos" style={{ width: `${Math.round(active.finbert.pos * 100)}%` }} />
          <span className="cm-tone-strip__neu" style={{ width: `${Math.round(active.finbert.neu * 100)}%` }} />
          <span className="cm-tone-strip__neg" style={{ width: `${Math.round(active.finbert.neg * 100)}%` }} />
        </div>
        <div className="cm-rationale-line">
          <span className="cm-micro-label">{t('preview.cat.rationale')}</span>
          <p>{activeRationale}</p>
        </div>
      </div>

      {showCuprum ? (
        <div className="cm-cuprum-dock-preview" role="region" aria-label={t('preview.cat.cuprumAria')}>
          <picture className="cm-cuprum-dock-preview__img">
            <source srcSet={`/assets/cuprum/${active.assetStem}.webp`} type="image/webp" />
            <img
              src={`/assets/cuprum/${active.assetStem}.png`}
              alt={t('preview.cat.cuprumAlt', { state: activeLabel })}
              width={48}
              height={48}
              loading="lazy"
              decoding="async"
            />
          </picture>
          <div>
            <span className="cm-micro-label cm-cuprum-dock-preview__label">
              Cuprum · {activeLabel}
            </span>
            <p>{activeLine}</p>
          </div>
        </div>
      ) : null}

      <p className="cm-stage-frame__note">
        {t('preview.cat.note')}
      </p>
    </div>
  );
}
