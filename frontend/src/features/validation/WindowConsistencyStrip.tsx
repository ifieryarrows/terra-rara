import { usePreferences } from '../../contexts/PreferencesContext';
import { clamp01, isFiniteNum } from '../evidence/evidence-format';

export type WindowFilter = 'all' | 'da_below_50' | 'sharpe_below_0';

export interface NormalizedWindowMetric {
  raw: Record<string, unknown>;
  index: number;
  label: string | number;
  da: number | null;
  sharpe: number | null;
  mae: number | null;
  rmse: number | null;
  vr: number | null;
}

export function normalizeWindowMetrics(windows: Array<Record<string, unknown>>): NormalizedWindowMetric[] {
  return windows.map((w, index) => {
    const rawDa = w.directional_accuracy ?? w.da;
    const rawSharpe = w.sharpe_ratio ?? w.sharpe;
    const rawId = w.window_id;
    return {
      raw: w,
      index,
      label: typeof rawId === 'string' || typeof rawId === 'number' ? rawId : index + 1,
      da: isFiniteNum(rawDa) ? rawDa : null,
      sharpe: isFiniteNum(rawSharpe) ? rawSharpe : null,
      mae: isFiniteNum(w.mae) ? w.mae : null,
      rmse: isFiniteNum(w.rmse) ? w.rmse : null,
      vr: isFiniteNum(w.variance_ratio) ? w.variance_ratio : null,
    };
  });
}

function medianOf(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export interface WindowConsistencyStripProps {
  windows: NormalizedWindowMetric[];
  filter: WindowFilter;
  onFilterChange: (next: WindowFilter) => void;
}

export function WindowConsistencyStrip({
  windows,
  filter,
  onFilterChange,
}: WindowConsistencyStripProps) {
  const { t, fmt } = usePreferences();
  if (!windows.length) return null;

  const daValues = windows.map((w) => w.da).filter((v): v is number => v !== null);
  const sharpeValues = windows.map((w) => w.sharpe).filter((v): v is number => v !== null);
  const daGe50Count = daValues.filter((v) => v >= 0.5).length;
  const daBelow50Count = daValues.filter((v) => v < 0.5).length;
  const sharpeGe0Count = sharpeValues.filter((v) => v >= 0).length;
  const sharpeBelow0Count = sharpeValues.filter((v) => v < 0).length;
  const medianDa = medianOf(daValues);
  const maxAbsSharpe = sharpeValues.reduce((acc, v) => Math.max(acc, Math.abs(v)), 0) || 1;

  const chips: Array<{ id: WindowFilter; label: string; count: number }> = [
    { id: 'all', label: t('window.all'), count: windows.length },
    { id: 'da_below_50', label: `DA < ${fmt.pct(0.5, 0)}`, count: daBelow50Count },
    { id: 'sharpe_below_0', label: 'Sharpe < 0', count: sharpeBelow0Count },
  ];

  return (
    <div className="cm-ev-strip">
      {/* Factual cross-window consistency counts + filter controls */}
      <div className="cm-ev-band-head text-xs">
        <div className="flex flex-wrap items-center gap-1.5 cm-tabular">
          <span className="cm-ev-pill">
            DA ≥ {fmt.pct(0.5, 0)}: {daValues.length ? `${daGe50Count}/${daValues.length}` : '—'}
          </span>
          <span className="cm-ev-pill">
            Sharpe ≥ 0: {sharpeValues.length ? `${sharpeGe0Count}/${sharpeValues.length}` : '—'}
          </span>
          {/* 1-decimal display avoids colliding with exact 0.00% cell assertions */}
          <span className="cm-ev-pill">
            {t('window.medianDa')} {medianDa !== null ? fmt.pct(medianDa, 1) : '—'}
          </span>
        </div>

        <div className="cm-ev-filter-row m-0" role="group" aria-label={t('window.filterAria')}>
          {chips.map((chip) => (
            <button
              key={chip.id}
              type="button"
              className="cm-filter-chip cm-ev-filter-chip-btn cm-tabular"
              aria-pressed={filter === chip.id}
              onClick={() => onFilterChange(chip.id)}
            >
              {chip.label} ({chip.count})
            </button>
          ))}
        </div>
      </div>

      {/* Flush DA consistency & Sharpe polarity strip (zero nested box) */}
      <div
        className="cm-ev-strip__chart"
        role="img"
        aria-label={t('window.stripAria', {
          total: windows.length,
          daGe: daGe50Count,
          daTotal: daValues.length,
          shGe: sharpeGe0Count,
          shTotal: sharpeValues.length,
        })}
      >
        <div>
          <div className="flex justify-between items-center text-[10px] uppercase tracking-[0.1em] text-[var(--cm-muted)] mb-1">
            <span>{t('window.perWindowDa')}</span>
            <span>W1 → W{windows.length}</span>
          </div>
          <div className="cm-ev-strip__bars" aria-hidden="true">
            <span className="cm-ev-strip__refline" style={{ bottom: '50%' }} />
            {windows.map((w) => {
              const scale = w.da !== null ? Math.max(0.03, clamp01(w.da)) : 0.03;
              const tone =
                w.da === null
                  ? ''
                  : w.da >= 0.5
                    ? 'cm-ev-strip__bar--good'
                    : 'cm-ev-strip__bar--bad';
              return (
                <span
                  key={w.index}
                  className={`cm-ev-strip__bar ${tone}`}
                  style={{ transform: `scaleY(${scale.toFixed(4)})` }}
                  title={t('window.tooltipDa', { label: w.label, value: w.da !== null ? fmt.pct(w.da, 1) : '—' })}
                />
              );
            })}
          </div>
        </div>

        {sharpeValues.length > 0 && (
          <div>
            <div className="flex justify-between items-center text-[10px] uppercase tracking-[0.1em] text-[var(--cm-muted)] mb-1">
              <span>{t('window.perWindowSharpe')}</span>
              <span>{t('window.baseline0')}</span>
            </div>
            <div
              className="cm-ev-strip__polarity"
              style={{ gridTemplateColumns: `repeat(${windows.length}, minmax(0, 1fr))` }}
              aria-hidden="true"
            >
              <span className="cm-ev-strip__zero" />
              {windows.map((w) => {
                const isPos = w.sharpe !== null && w.sharpe > 0;
                const isNeg = w.sharpe !== null && w.sharpe < 0;
                const mag = w.sharpe !== null ? Math.max(0.06, Math.min(1, Math.abs(w.sharpe) / maxAbsSharpe)) : 0;
                return (
                  <div
                    key={w.index}
                    className="cm-ev-strip__pol-col"
                    title={t('window.tooltipSharpe', { label: w.label, value: w.sharpe !== null ? fmt.num(w.sharpe, 3, { useGrouping: false }) : '—' })}
                  >
                    <div className="cm-ev-strip__pol-pos">
                      {isPos && <span style={{ transform: `scaleY(${mag.toFixed(4)})` }} />}
                    </div>
                    <div className="cm-ev-strip__pol-neg">
                      {isNeg && <span style={{ transform: `scaleY(${mag.toFixed(4)})` }} />}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
