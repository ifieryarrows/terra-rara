import { memo, useId, useMemo, useRef, useState } from 'react';
import clsx from 'clsx';
import { AlertTriangle, ChevronRight, Info, Star } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { highlightQuantMetrics } from '../../utils/quantHighlight';
import type {
  LongTermMacroPillar,
  LongTermMacroScorecard,
  LongTermPillarKey,
  LongTermStance,
} from '../../types';

const CANONICAL_AXES: ReadonlyArray<{ key: LongTermPillarKey; shortLabel: string; fallbackLabel: string }> = [
  { key: 'trend_structure', shortLabel: 'Trend', fallbackLabel: 'Trend Structure' },
  { key: 'usd_macro', shortLabel: 'USD & Macro', fallbackLabel: 'USD & Macro' },
  { key: 'china_industrial_demand', shortLabel: 'China Demand', fallbackLabel: 'China & Industrial Demand' },
  { key: 'cross_asset_confirmation', shortLabel: 'Cross-Asset', fallbackLabel: 'Cross-Asset Confirmation' },
  { key: 'physical_positioning', shortLabel: 'Physical & Pos.', fallbackLabel: 'Physical & Positioning' },
];

const RING_LEVELS = [20, 40, 60, 80, 100] as const;
const CX = 190;
const CY = 160;
const RADIUS = 98;
const LABEL_OFFSET = 26;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function clampScorePct(value: number): number {
  return Math.max(0, Math.min(100, value));
}

function stanceToneClass(stance?: LongTermStance | string | null): string {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH') return 'cm-tone-good';
  if (norm === 'BEARISH') return 'cm-tone-bad';
  return 'cm-tone-copper';
}

function stanceGlyph(stance?: LongTermStance | string | null): string {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH') return '▲';
  if (norm === 'BEARISH') return '▼';
  return '■';
}

function polarPoint(index: number, total: number, r: number): { x: number; y: number } {
  const angle = -Math.PI / 2 + (index * 2 * Math.PI) / total;
  return {
    x: CX + Math.cos(angle) * r,
    y: CY + Math.sin(angle) * r,
  };
}

function textAnchorForIndex(index: number): 'middle' | 'start' | 'end' {
  if (index === 0) return 'middle';
  if (index === 1 || index === 2) return 'start';
  return 'end';
}

/** Closed Catmull-Rom to cubic Bezier path for an organic Simply Wall St-style snowflake. */
function buildOrganicClosedPath(pts: Array<{ x: number; y: number }>, tension = 0.28): string {
  const n = pts.length;
  if (n < 3) return '';
  let d = `M ${pts[0].x.toFixed(1)},${pts[0].y.toFixed(1)}`;
  for (let i = 0; i < n; i += 1) {
    const p0 = pts[(i - 1 + n) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const p3 = pts[(i + 2) % n];
    const cp1x = p1.x + (p2.x - p0.x) * tension;
    const cp1y = p1.y + (p2.y - p0.y) * tension;
    const cp2x = p2.x - (p3.x - p1.x) * tension;
    const cp2y = p2.y - (p3.y - p1.y) * tension;
    d += ` C ${cp1x.toFixed(1)},${cp1y.toFixed(1)} ${cp2x.toFixed(1)},${cp2y.toFixed(1)} ${p2.x.toFixed(1)},${p2.y.toFixed(1)}`;
  }
  return `${d} Z`;
}

export interface CopperRadarCardProps {
  scorecard?: LongTermMacroScorecard | null;
  opportunities?: string[];
  risks?: string[];
  biasWarning?: string | null;
  className?: string;
}

interface AxisEntry {
  key: LongTermPillarKey;
  shortLabel: string;
  label: string;
  pillar: LongTermMacroPillar | null;
  scorePct: number | null;
  summary: string | null;
}

export const CopperRadarCard = memo(function CopperRadarCard({
  scorecard,
  opportunities = [],
  risks = [],
  biasWarning = null,
  className,
}: CopperRadarCardProps) {
  const { locale, t } = usePreferences();
  const tr = locale === 'tr';
  const uid = useId().replace(/:/g, '');
  const [view, setView] = useState<'radar' | 'data' | 'numbers'>('radar');
  const [activeAxisKey, setActiveAxisKey] = useState<LongTermPillarKey | null>(null);
  const [focusedPillarKey, setFocusedPillarKey] = useState<LongTermPillarKey | null>(null);
  const [showAllChecks, setShowAllChecks] = useState(false);
  const groupRefs = useRef<Partial<Record<LongTermPillarKey, HTMLDivElement | null>>>({});

  const handleJumpToNumbers = (key: LongTermPillarKey) => {
    setFocusedPillarKey(key);
    setView('numbers');
    window.requestAnimationFrame(() => {
      const target = groupRefs.current[key];
      if (target && typeof target.scrollIntoView === 'function') {
        target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  };

  const axes = useMemo<AxisEntry[]>(() => {
    const pillarsMap = scorecard?.pillars ?? {};
    return CANONICAL_AXES.map(({ key, shortLabel, fallbackLabel }) => {
      const pillar = pillarsMap[key] ?? null;
      const validScore = pillar && finite(pillar.score_pct) ? clampScorePct(pillar.score_pct) : null;
      return {
        key,
        shortLabel,
        label: pillar?.label || fallbackLabel,
        pillar,
        scorePct: validScore,
        summary: pillar?.summary?.trim() || null,
      };
    });
  }, [scorecard?.pillars]);

  const plottedAxes = useMemo(
    () => axes.map((axis, idx) => ({ ...axis, idx })).filter((axis) => axis.scorePct !== null),
    [axes],
  );
  const canRenderPolygon = plottedAxes.length >= 3;

  const organicPath = useMemo(() => {
    if (!canRenderPolygon) return '';
    const pts = plottedAxes.map((axis) =>
      polarPoint(axis.idx, CANONICAL_AXES.length, (axis.scorePct! / 100) * RADIUS),
    );
    return buildOrganicClosedPath(pts);
  }, [canRenderPolygon, plottedAxes]);

  const compositeScoreText = finite(scorecard?.composite_score)
    ? `${scorecard!.composite_score >= 0 ? '+' : ''}${scorecard!.composite_score.toFixed(2)}`
    : '—';

  const cleanOpportunities = opportunities.filter(Boolean);
  const cleanRisks = risks.filter(Boolean);
  const hasCommentaryNotes = cleanOpportunities.length > 0 || cleanRisks.length > 0 || Boolean(biasWarning?.trim());
  const hasExtraChecks = cleanOpportunities.length > 2 || cleanRisks.length > 2;
  const visibleOpportunities = showAllChecks ? cleanOpportunities : cleanOpportunities.slice(0, 2);
  const visibleRisks = showAllChecks ? cleanRisks : cleanRisks.slice(0, 2);
  const pillarsWithMetrics = useMemo(
    () => axes.filter((axis) => (axis.pillar?.metrics?.length ?? 0) > 0),
    [axes],
  );
  const activeAxisMeta = useMemo(() => {
    if (!activeAxisKey) return null;
    const idx = axes.findIndex((a) => a.key === activeAxisKey);
    if (idx < 0) return null;
    const axis = axes[idx];
    if (axis.scorePct === null) return null;
    const pt = polarPoint(idx, CANONICAL_AXES.length, (axis.scorePct / 100) * RADIUS);
    const leftPct = Math.max(18, Math.min(82, (pt.x / 380) * 100));
    const topPct = Math.max(10, Math.min(84, (pt.y / 320) * 100));
    return { axis, leftPct, topPct, placeAbove: pt.y > CY };
  }, [activeAxisKey, axes]);

  return (
    <div className={clsx('cm-radar-card', className)} data-testid="copper-radar-card">
      <div className="cm-radar-card__head">
        <div>
          <span className="cm-radar-card__eyebrow">{tr ? '5 Sütunlu Yapısal Skor Kartı' : '5-Pillar Structural Scorecard'}</span>
          <div className="cm-radar-card__title-row">
            <h3 className="cm-radar-card__title">{tr ? 'Bakır Yapısal Radarı' : 'Copper Structural Radar'}</h3>
            {scorecard && (
              <span
                className={clsx('cm-radar-card__composite cm-tabular', stanceToneClass(scorecard.composite_stance))}
                data-testid="copper-radar-composite"
              >
                {stanceGlyph(scorecard.composite_stance)} {scorecard.composite_stance} · {compositeScoreText}
              </span>
            )}
          </div>
        </div>

        <div className="cm-radar-toggle" role="group" aria-label="Radar display mode">
          <button
            type="button"
            aria-pressed={view === 'radar'}
            className={clsx('cm-radar-toggle__btn', view === 'radar' && 'is-active')}
            onClick={() => setView('radar')}
          >
            {tr ? 'Radar' : 'Radar'}
          </button>
          <button
            type="button"
            aria-pressed={view === 'data'}
            className={clsx('cm-radar-toggle__btn', view === 'data' && 'is-active')}
            onClick={() => setView('data')}
          >
            {tr ? 'Veri' : 'Data'}
          </button>
          <button
            type="button"
            aria-pressed={view === 'numbers'}
            className={clsx('cm-radar-toggle__btn', view === 'numbers' && 'is-active')}
            onClick={() => setView('numbers')}
          >
            {t('radar.numbers')}
          </button>
        </div>
      </div>

      {view === 'radar' ? (
        <div className="cm-radar-visual">
          <div className="cm-radar-svg-wrap">
          <svg
            viewBox="0 0 380 320"
            className="cm-radar-svg"
            role="img"
            aria-label={`5-pillar copper structural radar: ${axes
              .map((a) => `${a.label} ${a.scorePct !== null ? `${Math.round(a.scorePct)} out of 100` : 'unavailable'}`)
              .join(', ')}`}
          >
            <defs>
              <radialGradient id={`${uid}-copper-snow`} cx="50%" cy="50%" r="55%">
                <stop offset="0%" stopColor="var(--cm-copper)" stopOpacity="0.46" />
                <stop offset="100%" stopColor="var(--cm-copper-strong)" stopOpacity="0.16" />
              </radialGradient>
            </defs>

            {RING_LEVELS.map((level) => {
              const r = (level / 100) * RADIUS;
              const ringPoints = CANONICAL_AXES.map((_, idx) => {
                const pt = polarPoint(idx, CANONICAL_AXES.length, r);
                return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
              }).join(' ');
              return (
                <polygon
                  key={level}
                  points={ringPoints}
                  className={clsx('cm-radar-ring', level === 60 && 'cm-radar-ring--mid')}
                />
              );
            })}

            {axes.map((axis, idx) => {
              const outer = polarPoint(idx, CANONICAL_AXES.length, RADIUS);
              const isHighlighted = activeAxisKey === axis.key;
              return (
                <line
                  key={axis.key}
                  x1={CX}
                  y1={CY}
                  x2={outer.x}
                  y2={outer.y}
                  className={clsx(
                    'cm-radar-spoke',
                    axis.scorePct === null && 'cm-radar-spoke--missing',
                    isHighlighted && 'is-highlighted',
                  )}
                />
              );
            })}

            {canRenderPolygon && (
              <path
                d={organicPath}
                fill={`url(#${uid}-copper-snow)`}
                className="cm-radar-polygon"
                data-testid="copper-radar-polygon"
              />
            )}

            {axes.map((axis, idx) => {
              if (axis.scorePct === null) return null;
              const pt = polarPoint(idx, CANONICAL_AXES.length, (axis.scorePct / 100) * RADIUS);
              const isHighlighted = activeAxisKey === axis.key;
              return (
                <circle
                  key={`${axis.key}-dot`}
                  cx={pt.x}
                  cy={pt.y}
                  r={isHighlighted ? 5.5 : 3.5}
                  tabIndex={0}
                  role="button"
                  aria-label={`${axis.label}: ${Math.round(axis.scorePct)} out of 100`}
                  className={clsx('cm-radar-vertex', isHighlighted && 'is-highlighted')}
                  data-testid={`radar-vertex-${axis.key}`}
                  onMouseEnter={() => setActiveAxisKey(axis.key)}
                  onMouseLeave={() => setActiveAxisKey(null)}
                  onFocus={() => setActiveAxisKey(axis.key)}
                  onBlur={() => setActiveAxisKey(null)}
                  onClick={() => {
                    if ((axis.pillar?.metrics?.length ?? 0) > 0) handleJumpToNumbers(axis.key);
                  }}
                />
              );
            })}

            {axes.map((axis, idx) => {
              const labelRadius = RADIUS + LABEL_OFFSET;
              const pt = polarPoint(idx, CANONICAL_AXES.length, labelRadius);
              const anchor = textAnchorForIndex(idx);
              const yAdjust = idx === 0 ? -4 : idx === 2 || idx === 3 ? 10 : 0;
              return (
                <g
                  key={`${axis.key}-label`}
                  transform={`translate(${pt.x.toFixed(1)}, ${(pt.y + yAdjust).toFixed(1)})`}
                  className={clsx('cm-radar-label-group', activeAxisKey === axis.key && 'is-highlighted')}
                  onMouseEnter={() => setActiveAxisKey(axis.key)}
                  onMouseLeave={() => setActiveAxisKey(null)}
                >
                  <text textAnchor={anchor} className="cm-radar-axis-label">
                    {axis.shortLabel}
                  </text>
                  <text
                    textAnchor={anchor}
                    y={15}
                    className={clsx(
                      'cm-radar-axis-score cm-tabular',
                      axis.scorePct === null ? 'is-missing' : '',
                    )}
                  >
                    {axis.scorePct !== null ? `${Math.round(axis.scorePct)}/100` : '—'}
                  </text>
                </g>
              );
            })}
          </svg>
          {activeAxisMeta && (
            <div
              className={clsx('cm-radar-vertex-tooltip', activeAxisMeta.placeAbove ? 'is-above' : 'is-below')}
              data-testid="radar-vertex-tooltip"
              role="tooltip"
              style={{ left: `${activeAxisMeta.leftPct}%`, top: `${activeAxisMeta.topPct}%` }}
            >
              <div className="cm-radar-vertex-tooltip__head cm-tabular">
                <strong>{activeAxisMeta.axis.label}</strong>
                <span className={activeAxisMeta.axis.pillar ? stanceToneClass(activeAxisMeta.axis.pillar.stance) : 'cm-tone-neutral'}>
                  {Math.round(activeAxisMeta.axis.scorePct!)}/100
                </span>
              </div>
              {activeAxisMeta.axis.summary && (
                <p>{highlightQuantMetrics(activeAxisMeta.axis.summary)}</p>
              )}
            </div>
          )}
          </div>

          {!canRenderPolygon && (
            <p className="cm-radar-missing-note" role="status">
              <Info size={13} aria-hidden="true" />
              <span>{tr ? 'Yapısal poligon çizmek için en az üç makro sütun gerekiyor.' : 'Fewer than three macro pillars are available to plot the structural polygon.'}</span>
            </p>
          )}

          <ul className="cm-radar-summaries" aria-label="Pillar summaries">
            {axes.map((axis) => (
              <li
                key={axis.key}
                className={clsx('cm-radar-summary-row', activeAxisKey === axis.key && 'is-highlighted')}
                data-testid={`macro-pillar-${axis.key}`}
                onMouseEnter={() => setActiveAxisKey(axis.key)}
                onMouseLeave={() => setActiveAxisKey(null)}
              >
                <div className="cm-radar-summary-row__top">
                  <span className="cm-radar-summary-row__label">{axis.label}</span>
                  <span
                    className={clsx(
                      'cm-radar-summary-row__score cm-tabular',
                      axis.pillar ? stanceToneClass(axis.pillar.stance) : 'cm-tone-neutral',
                    )}
                  >
                    {axis.scorePct !== null && axis.pillar
                      ? `${stanceGlyph(axis.pillar.stance)} ${Math.round(axis.scorePct)}/100`
                      : '—'}
                  </span>
                </div>
                <p className="cm-radar-summary-row__text">
                  {axis.summary ?? 'Data unavailable in current snapshot.'}
                </p>
              </li>
            ))}
          </ul>
        </div>
      ) : view === 'data' ? (
        <div className="cm-radar-data-wrap">
          <table className="cm-hairline-table cm-radar-data-table">
            <caption className="sr-only">Structural radar pillar scores and stances</caption>
            <thead>
              <tr>
                <th scope="col">{tr ? 'Sütun' : 'Pillar'}</th>
                <th scope="col">{tr ? 'Skor' : 'Score'}</th>
                <th scope="col">{tr ? 'Duruş' : 'Stance'}</th>
                <th scope="col">{tr ? 'Özet' : 'Summary'}</th>
              </tr>
            </thead>
            <tbody>
              {axes.map((axis) => {
                const hasMetrics = (axis.pillar?.metrics?.length ?? 0) > 0;
                return (
                <tr key={axis.key} data-testid={`macro-pillar-${axis.key}`}>
                  <th scope="row">
                    {hasMetrics ? (
                      <button
                        type="button"
                        className="cm-radar-pillar-link"
                        onClick={() => handleJumpToNumbers(axis.key)}
                      >
                        {axis.label}
                      </button>
                    ) : (
                      axis.label
                    )}
                  </th>
                  <td className="cm-tabular">
                    {axis.scorePct !== null ? `${Math.round(axis.scorePct)}/100` : '—'}
                  </td>
                  <td className={axis.pillar ? stanceToneClass(axis.pillar.stance) : 'cm-tone-neutral'}>
                    {axis.pillar ? `${stanceGlyph(axis.pillar.stance)} ${axis.pillar.stance}` : '—'}
                  </td>
                  <td>{axis.summary ?? 'Unavailable'}</td>
                </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="cm-radar-data-wrap cm-radar-numbers" data-testid="copper-radar-numbers">
          {pillarsWithMetrics.length > 0 ? (
            pillarsWithMetrics.map((axis) => (
              <div
                key={axis.key}
                ref={(el) => {
                  groupRefs.current[axis.key] = el;
                }}
                className={clsx('cm-radar-numbers__group', focusedPillarKey === axis.key && 'is-focused')}
                data-testid={`radar-numbers-group-${axis.key}`}
              >
                <div className="cm-radar-numbers__head">
                  <span>{axis.label}</span>
                  <span className={clsx('cm-tabular', axis.pillar ? stanceToneClass(axis.pillar.stance) : 'cm-tone-neutral')}>
                    {axis.scorePct !== null ? `${Math.round(axis.scorePct)}/100` : '—'}
                  </span>
                </div>
                <table className="cm-hairline-table cm-radar-data-table">
                  <tbody>
                    {axis.pillar!.metrics.map((metric) => (
                      <tr key={`${axis.key}-${metric.name}`}>
                        <th scope="row">{metric.name}</th>
                        <td className="cm-tabular">{metric.formatted_value}</td>
                        <td className={clsx('text-right cm-tabular', stanceToneClass(metric.signal))}>
                          {stanceGlyph(metric.signal)} {metric.signal}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))
          ) : (
            <p className="cm-radar-missing-note" role="status">
              <Info size={13} aria-hidden="true" />
              <span>{t('radar.noMetrics')}</span>
            </p>
          )}
        </div>
      )}

      {/* Simply Wall St-style concise Rewards & Risk Analysis */}
      {hasCommentaryNotes && (
        <div className="cm-radar-analysis">
          <div className="cm-radar-analysis__col cm-radar-analysis__col--rewards">
            <h4>
              <span>{tr ? 'Avantajlar' : 'Rewards'}</span>
            </h4>
            {visibleOpportunities.length > 0 ? (
              <ul className="cm-sws-checks">
                {visibleOpportunities.map((item, idx) => (
                  <li key={idx} className="cm-sws-check cm-sws-check--reward">
                    <Star size={12} className="cm-sws-check__icon" fill="currentColor" aria-hidden="true" />
                    <span>{highlightQuantMetrics(item)}</span>
                    <ChevronRight size={12} className="cm-sws-check__caret" aria-hidden="true" />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="cm-radar-analysis__empty">{tr ? 'Aktif avantaj notu bulunmuyor.' : 'No active reward notes published.'}</p>
            )}
          </div>

          <div className="cm-radar-analysis__col cm-radar-analysis__col--risks">
            <h4>
              <span>{tr ? 'Risk Analizi' : 'Risk Analysis'}</span>
            </h4>
            {biasWarning?.trim() && (
              <p className="cm-radar-analysis__warning" role="note">
                {biasWarning.trim()}
              </p>
            )}
            {visibleRisks.length > 0 ? (
              <ul className="cm-sws-checks">
                {visibleRisks.map((item, idx) => (
                  <li key={idx} className="cm-sws-check cm-sws-check--risk">
                    <AlertTriangle size={12} className="cm-sws-check__icon" aria-hidden="true" />
                    <span>{highlightQuantMetrics(item)}</span>
                    <ChevronRight size={12} className="cm-sws-check__caret" aria-hidden="true" />
                  </li>
                ))}
              </ul>
            ) : !biasWarning?.trim() ? (
              <p className="cm-radar-analysis__empty">{tr ? 'Aktif risk uyarısı bulunmuyor.' : 'No active risk warnings published.'}</p>
            ) : null}
          </div>

          {hasExtraChecks && (
            <div className="cm-radar-analysis__footer">
              <button
                type="button"
                className="cm-sws-checks-btn"
                aria-expanded={showAllChecks}
                onClick={() => setShowAllChecks((prev) => !prev)}
              >
                {showAllChecks ? t('radar.hideChecks') : t('radar.seeAllChecks')}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
});
