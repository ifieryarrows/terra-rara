import { useMemo, useState } from 'react';
import { usePreferences } from '../../../contexts/PreferencesContext';
import type { TranslationKey } from '../../../i18n/locales/en';
import { STRUCTURAL_COMMITTEES, type RadarPillarPoint, type StructuralHorizonKey } from '../preview-data';

const HORIZONS: readonly StructuralHorizonKey[] = ['20D', '60D', '120D'];
const VIEW_W = 356;
const VIEW_H = 264;
const CX = VIEW_W / 2;
const CY = VIEW_H / 2 + 4;
const MAX_R = 76;
const RINGS = [0.25, 0.5, 0.75, 1] as const;

const PILLAR_SHORT_KEYS: readonly TranslationKey[] = [
  'preview.sc.short.trend',
  'preview.sc.short.usd',
  'preview.sc.short.china',
  'preview.sc.short.cross',
  'preview.sc.short.physical',
];

function polar(index: number, total: number, radius: number): [number, number] {
  const angle = -Math.PI / 2 + (index * 2 * Math.PI) / total;
  return [CX + Math.cos(angle) * radius, CY + Math.sin(angle) * radius];
}

function polygonPoints(radiusFn: (i: number) => number, total: number): string {
  return Array.from({ length: total }, (_, i) => {
    const [x, y] = polar(i, total, radiusFn(i));
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
}

function CopperRadarSvg({ pillars, composite }: { pillars: readonly RadarPillarPoint[]; composite: number }) {
  const { t, fmt } = usePreferences();
  const total = pillars.length;
  const geom = useMemo(() => {
    const grid = RINGS.map(r => polygonPoints(() => MAX_R * r, total));
    const axes = pillars.map((p, i) => {
      const [x, y] = polar(i, total, MAX_R);
      const [lx, ly] = polar(i, total, MAX_R + 24);
      const [dx, dy] = polar(i, total, (p.score / 100) * MAX_R);
      const anchor: 'middle' | 'start' | 'end' = lx < CX - 10 ? 'end' : lx > CX + 10 ? 'start' : 'middle';
      return { p, x, y, lx, ly, dx, dy, anchor, shortKey: PILLAR_SHORT_KEYS[i] };
    });
    const dataPoly = polygonPoints(i => (pillars[i].score / 100) * MAX_R, total);
    return { grid, axes, dataPoly };
  }, [pillars, total]);

  return (
    <svg
      className="cm-radar-svg"
      viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
      role="img"
      aria-label={t('preview.sc.radarAria', { score: fmt.int(composite) })}
    >
      <title>{t('preview.sc.radarTitle')}</title>
      {geom.grid.map((pts, idx) => (
        <polygon
          key={RINGS[idx]}
          points={pts}
          fill="none"
          stroke="rgba(255,255,255,0.08)"
          strokeWidth={idx === RINGS.length - 1 ? 1 : 0.75}
        />
      ))}
      {geom.axes.map(axis => (
        <line
          key={axis.p.label}
          x1={CX}
          y1={CY}
          x2={axis.x}
          y2={axis.y}
          stroke="rgba(255,255,255,0.075)"
          strokeWidth="0.75"
        />
      ))}
      <polygon
        points={geom.dataPoly}
        fill="rgba(226,154,95,0.20)"
        stroke="#e29a5f"
        strokeWidth="1.75"
        strokeLinejoin="round"
      />
      {geom.axes.map(axis => (
        <g key={axis.p.shortLabel}>
          <circle cx={axis.dx} cy={axis.dy} r="3" fill="#e29a5f" stroke="#07090e" strokeWidth="1.2" />
          <text
            x={axis.lx}
            y={axis.ly - 2}
            textAnchor={axis.anchor}
            fill="#c7d0de"
            fontSize="10"
            fontWeight="500"
          >
            {axis.shortKey ? t(axis.shortKey) : axis.p.shortLabel}
          </text>
          <text
            x={axis.lx}
            y={axis.ly + 10}
            textAnchor={axis.anchor}
            fill="#e29a5f"
            fontSize="9.5"
            className="cm-tabular"
          >
            {fmt.int(axis.p.score)}
          </text>
        </g>
      ))}
      <text x={CX} y={CY + 4} textAnchor="middle" fill="#f4f6fa" fontSize="19" fontWeight="500" className="cm-tabular">
        {fmt.int(composite)}
      </text>
      <text x={CX} y={CY + 16} textAnchor="middle" fill="#8e9bb0" fontSize="8" letterSpacing="0.12em">
        {t('preview.sc.score')}
      </text>
    </svg>
  );
}

export function StructuralCommitteePreview() {
  const { t, fmt } = usePreferences();
  const [horizon, setHorizon] = useState<StructuralHorizonKey>('20D');
  const active = STRUCTURAL_COMMITTEES[horizon];
  const noteKeys = [
    `preview.sc.${horizon}.note1`,
    `preview.sc.${horizon}.note2`,
    `preview.sc.${horizon}.note3`,
  ] as const;

  return (
    <div className="cm-stage-frame">
      <div className="cm-stage-frame__head">
        <div className="cm-stage-frame__title">
          <span className="cm-micro-label">{t('preview.sc.kicker')}</span>
          <h3>{t(`preview.sc.${horizon}.label`)}</h3>
        </div>
        <span className="cm-fixture-label">{t('preview.illustrativeShort')}</span>
      </div>

      <div className="cm-hairline-tabs" role="tablist" aria-label={t('preview.sc.horizonAria')}>
        {HORIZONS.map(key => {
          const isSelected = key === horizon;
          return (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={isSelected}
              className={`cm-hairline-tab${isSelected ? ' is-active' : ''}`}
              onClick={() => setHorizon(key)}
            >
              {key.replace('D', t('chart.daySuffix'))}
            </button>
          );
        })}
      </div>

      <div className="cm-macro-preview-grid">
        <div className="cm-radar-wrap">
          <CopperRadarSvg pillars={active.radar} composite={active.compositeScore} />
        </div>

        <div className="cm-committee-col" aria-label={t('preview.sc.weightsAria', { horizon })}>
          <p className="cm-micro-label cm-committee-col__label">{t('preview.sc.weightsTitle')}</p>
          <div className="cm-weight-stack">
            {active.weights.map((item, idx) => (
              <div key={item.model} className="cm-weight-item">
                <div className="cm-weight-item__head">
                  <span>{item.model}</span>
                  <strong className="cm-tabular">{fmt.pct(item.weight, 0)}</strong>
                </div>
                <div className="cm-hairline-meter" aria-hidden="true">
                  <span style={{ transform: `scaleX(${item.weight})` }} />
                </div>
                <small>{t(noteKeys[idx] ?? 'preview.sc.20D.note1')}</small>
              </div>
            ))}
          </div>
          <p className="cm-spread-note cm-mono">{t(`preview.sc.${horizon}.spread`)}</p>
        </div>
      </div>

      <p className="cm-stage-frame__note cm-tabular">
        {t(`preview.sc.${horizon}.audit`)}{t('preview.sc.footSuffix')}
      </p>
    </div>
  );
}
