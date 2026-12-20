import { memo, useState } from 'react';
import clsx from 'clsx';
import { Sparkles } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { hasTranslationKey } from '../../i18n/translations';
import { CHANGELOG_ENTRIES } from './changelogData';

/** Four-point star glyph matching Anthropic-inspired starlit obsidian dots. */
function StarDot({ active }: { active: boolean }) {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
      className={clsx('cm-cl-star', active && 'is-active')}
    >
      <path
        d="M8 1L9.55 6.45L15 8L9.55 9.55L8 15L6.45 9.55L1 8L6.45 6.45L8 1Z"
        fill="currentColor"
      />
    </svg>
  );
}

export const ChangelogTimeline = memo(function ChangelogTimeline() {
  const { readyLocale, t } = usePreferences();
  const [activeId, setActiveId] = useState<string>(CHANGELOG_ENTRIES[0].id);

  const handleSelectEntry = (id: string) => {
    setActiveId(id);
    const target = document.getElementById(`cl-${id}`);
    if (target && typeof target.scrollIntoView === 'function') {
      target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  return (
    <div className="cm-cl-layout" data-testid="system-changelog">
      {/* Left main starlit vertical timeline */}
      <div className="cm-cl-rail">
        {CHANGELOG_ENTRIES.map((entry) => {
          const isActive = activeId === entry.id;
          return (
            <article
              key={entry.id}
              id={`cl-${entry.id}`}
              className={clsx('cm-cl-entry', isActive && 'is-active')}
              onMouseEnter={() => setActiveId(entry.id)}
            >
              <button
                type="button"
                className={clsx('cm-cl-dot-btn', isActive && 'is-active')}
                aria-pressed={isActive}
                aria-label={`${entry.date} ${entry.version}`}
                onClick={() => setActiveId(entry.id)}
              >
                <StarDot active={isActive} />
              </button>

              {/* Animated horizontal right-opening connector line */}
              <span className="cm-cl-beam" aria-hidden="true" />

              <div className="cm-cl-card">
                <div className="cm-cl-meta cm-tabular">
                  <time dateTime={entry.date}>{entry.date}</time>
                  <span className="cm-cl-ver cm-mono">{entry.version}</span>
                  <span className="cm-cl-cat">
                    {hasTranslationKey(`changelog.cat.${entry.category}`)
                      ? t(`changelog.cat.${entry.category}`)
                      : entry.category}
                  </span>
                </div>

                <h2 className="cm-cl-title cm-display-serif">{entry.title[readyLocale]}</h2>
                <p className="cm-cl-summary">{entry.summary[readyLocale]}</p>

                <ul className="cm-cl-bullets">
                  {entry.bullets[readyLocale].map((item, idx) => (
                    <li key={idx}>
                      <span>{item.text}</span>
                      {item.code && <code className="cm-cl-code cm-mono">{item.code}</code>}
                    </li>
                  ))}
                </ul>
              </div>
            </article>
          );
        })}
      </div>

      {/* Anthropic-style sticky right-hand date index */}
      <aside className="cm-cl-toc" aria-label={t('changelog.datesAria')}>
        <div className="cm-cl-toc__head">
          <Sparkles size={12} aria-hidden="true" />
          <span>{t('changelog.heading')}</span>
        </div>
        <nav>
          {CHANGELOG_ENTRIES.map((entry) => {
            const isActive = activeId === entry.id;
            return (
              <button
                key={entry.id}
                type="button"
                className={clsx('cm-cl-toc__link cm-tabular', isActive && 'is-active')}
                aria-current={isActive ? 'true' : undefined}
                onClick={() => handleSelectEntry(entry.id)}
              >
                <span>{entry.date}</span>
                <small className="cm-mono">{entry.version}</small>
              </button>
            );
          })}
        </nav>
      </aside>
    </div>
  );
});
