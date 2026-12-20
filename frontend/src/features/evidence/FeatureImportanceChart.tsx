import { SectionHeader } from '../../components/ui/SectionHeader';
import type { Influencer } from '../../types';
import { driverCategoryLabel, driverCategoryTone } from '../../utils/driverCategories';
import { importanceMethodMeta, isFiniteNum } from './evidence-format';

export interface FeatureImportanceChartProps {
  items: Influencer[];
  method?: string | null;
}

export function FeatureImportanceChart({ items, method }: FeatureImportanceChartProps) {
  const valid = items.filter((item) => isFiniteNum(item.importance) && item.importance >= 0);
  if (!valid.length) return null;

  const sorted = [...valid].sort((a, b) => b.importance - a.importance);
  const maxScore = sorted.reduce((acc, item) => Math.max(acc, item.importance), 0) || 1;
  const totalScore = sorted.reduce((acc, item) => acc + item.importance, 0);
  const methodInfo = importanceMethodMeta(method);

  return (
    <section>
      <SectionHeader
        eyebrow="FEATURE ATTRIBUTION"
        title="Model inputs"
        description={
          <>
            Relative feature importance from the published model. Importance describes model use, not a causal effect on price.{' '}
            <span className="inline-flex items-center gap-1.5 ml-1">
              <span className="cm-ev-pill cm-ev-pill--forecast">{methodInfo.label}</span>
            </span>
          </>
        }
      />
      <div className="cm-ev-frame">
        <div className="cm-ev-band-head text-xs text-[var(--cm-muted)]">
          <span>{methodInfo.description}</span>
          <span className="cm-tabular">{sorted.length} ranked inputs</span>
        </div>

        <ol className="m-0 p-0 list-none">
          {sorted.map((vi, idx) => {
            const relScale = Math.max(0, Math.min(1, vi.importance / maxScore));
            const sharePct = totalScore > 0 ? (vi.importance / totalScore) * 100 : null;
            const label = vi.label || vi.description || vi.feature;
            const showRawCode = vi.feature && vi.feature !== label;
            const catKey = vi.category || '';
            const catBadgeTone = catKey ? driverCategoryTone[catKey] ?? driverCategoryTone.Other : '';
            const catText = catKey ? driverCategoryLabel[catKey] ?? catKey : '';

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
                      <span className="font-medium text-[var(--cm-copper)]">{sharePct.toFixed(1)}%</span>
                    )}
                    <span className="text-[var(--cm-muted)]">{vi.importance.toFixed(4)}</span>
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
          Non-causal diagnostic: encoder weights and selection scores summarize which stationary features the checkpoint consulted most heavily.
        </p>
      </div>
    </section>
  );
}
