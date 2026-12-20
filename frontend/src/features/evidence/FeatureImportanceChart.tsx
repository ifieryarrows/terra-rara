import { SectionHeader } from '../../components/ui/SectionHeader';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeDriverCategory } from '../../i18n/domain';
import type { Influencer } from '../../types';
import { driverCategoryTone } from '../../utils/driverCategories';
import { importanceMethodMeta, isFiniteNum } from './evidence-format';

export interface FeatureImportanceChartProps {
  items: Influencer[];
  method?: string | null;
}

export function FeatureImportanceChart({ items, method }: FeatureImportanceChartProps) {
  const { readyLocale, t, fmt } = usePreferences();
  const valid = items.filter((item) => isFiniteNum(item.importance) && item.importance >= 0);
  if (!valid.length) return null;

  const sorted = [...valid].sort((a, b) => b.importance - a.importance);
  const maxScore = sorted.reduce((acc, item) => Math.max(acc, item.importance), 0) || 1;
  const totalScore = sorted.reduce((acc, item) => acc + item.importance, 0);
  const methodInfo = importanceMethodMeta(method, readyLocale, t);

  return (
    <section>
      <SectionHeader
        eyebrow={t('evidence.importanceEyebrow')}
        title={t('evidence.inputsTitle')}
        description={
          <>
            {t('evidence.inputsDesc')}{' '}
            <span className="inline-flex items-center gap-1.5 ml-1">
              <span className="cm-ev-pill cm-ev-pill--forecast">{methodInfo.label}</span>
            </span>
          </>
        }
      />
      <div className="cm-ev-frame">
        <div className="cm-ev-band-head text-xs text-[var(--cm-muted)]">
          <span>{methodInfo.description}</span>
          <span className="cm-tabular">{t('evidence.rankedInputs', { count: sorted.length })}</span>
        </div>

        <ol className="m-0 p-0 list-none">
          {sorted.map((vi, idx) => {
            const relScale = Math.max(0, Math.min(1, vi.importance / maxScore));
            const sharePct = totalScore > 0 ? (vi.importance / totalScore) : null;
            const label = vi.label || vi.description || vi.feature;
            const showRawCode = vi.feature && vi.feature !== label;
            const catKey = vi.category || '';
            const catBadgeTone = catKey ? driverCategoryTone[catKey] ?? driverCategoryTone.Other : '';
            const catText = catKey ? localizeDriverCategory(catKey, readyLocale, t) : '';

            return (
              <li key={`${vi.feature}-${idx}`} title={vi.feature} className="cm-ev-input-row space-y-2">
                <div className="flex flex-wrap justify-between items-baseline gap-2 text-sm">
                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                    <span className="cm-tabular text-xs text-[var(--cm-muted)] w-5 shrink-0">
                      {String(idx + 1).padStart(2, '0')}
                    </span>
                    {catKey && (
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded-[3px] uppercase tracking-wider shrink-0 ${catBadgeTone}`}
                      >
                        {catText}
                      </span>
                    )}
                    <span className="text-[var(--cm-text)] whitespace-normal break-words">{label}</span>
                    {showRawCode && (
                      <code className="cm-mono text-[11px] text-[var(--cm-muted)]">{vi.feature}</code>
                    )}
                  </div>
                  <div className="flex items-baseline gap-3 cm-tabular shrink-0 text-xs">
                    {sharePct !== null && (
                      <span className="font-medium text-[var(--cm-copper)]">{fmt.pct(sharePct, 1)}</span>
                    )}
                    <span className="text-[var(--cm-muted)]">{fmt.num(vi.importance, 4, { useGrouping: false })}</span>
                  </div>
                </div>
                <div className="cm-ev-bar-track" aria-hidden="true">
                  <span
                    className="cm-ev-bar-fill"
                    style={{ transform: `scaleX(${relScale.toFixed(4)})` }}
                  />
                </div>
              </li>
            );
          })}
        </ol>

        <p className="cm-ev-band-foot text-[11px] m-0">
          {t('evidence.inputsFoot')}
        </p>
      </div>
    </section>
  );
}
