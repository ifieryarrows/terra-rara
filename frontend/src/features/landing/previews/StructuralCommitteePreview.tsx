import { useMemo, useState } from 'react';
import { STRUCTURAL_COMMITTEES, type RadarPillarPoint, type StructuralHorizonKey } from '../preview-data';

const HORIZONS: readonly StructuralHorizonKey[] = ['20D', '60D', '120D'];
const VIEW_W = 356;
const VIEW_H = 264;
const CX = VIEW_W / 2;
const CY = VIEW_H / 2 + 4;
const MAX_R = 76;
const RINGS = [0.25, 0.5, 0.75, 1] as const;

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
  const total = pillars.length;
  const geom = useMemo(() => {
    const grid = RINGS.map(r => polygonPoints(() => MAX_R * r, total));
    const axes = pillars.map((p, i) => {
      const [x, y] = polar(i, total, MAX_R);
      const [lx, ly] = polar(i, total, MAX_R + 24);
      const [dx, dy] = polar(i, total, (p.score / 100) * MAX_R);
      const anchor: 'middle' | 'start' | 'end' = lx < CX - 10 ? 'end' : lx > CX + 10 ? 'start' : 'middle';
      return { p, x, y, lx, ly, dx, dy, anchor };
    });
    const dataPoly = polygonPoints(i => (pillars[i].score / 100) * MAX_R, total);
    return { grid, axes, dataPoly };
  }, [pillars, total]);

  return (
    <svg
      className="cm-radar-svg"
      viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
      role="img"
      aria-label={`Five-pillar copper fundamental radar scoring ${composite} out of 100`}
    >
      <title>Copper 5-Pillar Fundamental Radar</title>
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
            {axis.p.shortLabel}
          </text>
          <text
            x={axis.lx}
            y={axis.ly + 10}
            textAnchor={axis.anchor}
            fill="#e29a5f"
            fontSize="9.5"
            className="cm-tabular"
          >
            {axis.p.score}
          </text>
        </g>
      ))}
      <text x={CX} y={CY + 4} textAnchor="middle" fill="#f4f6fa" fontSize="19" fontWeight="500" className="cm-tabular">
        {composite}
      </text>
      <text x={CX} y={CY + 16} textAnchor="middle" fill="#8e9bb0" fontSize="8" letterSpacing="0.12em">
        SCORE
      </text>
    </svg>
  );
}

export function StructuralCommitteePreview() {
  const [horizon, setHorizon] = useState<StructuralHorizonKey>('20D');
  const active = STRUCTURAL_COMMITTEES[horizon];

  return (
    <div className="cm-stage-frame">
      <div className="cm-stage-frame__head">
        <div className="cm-stage-frame__title">
          <span className="cm-micro-label">Structural Engine v5 · 5-Pillar Scorecard</span>
          <h3>{active.label}</h3>
        </div>
        <span className="cm-fixture-label">Illustrative · deterministic fixture</span>
      </div>

      <div className="cm-hairline-tabs" role="tablist" aria-label="Structural committee horizon">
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
              {key}
            </button>
          );
        })}
      </div>

      <div className="cm-macro-preview-grid">
        <div className="cm-radar-wrap">
          <CopperRadarSvg pillars={active.radar} composite={active.compositeScore} />
        </div>

        <div className="cm-committee-col" aria-label={`${horizon} ensemble weights`}>
          <p className="cm-micro-label cm-committee-col__label">Committee Weights</p>
          <div className="cm-weight-stack">
            {active.weights.map(item => (
              <div key={item.model} className="cm-weight-item">
                <div className="cm-weight-item__head">
                  <span>{item.model}</span>
                  <strong className="cm-tabular">{Math.round(item.weight * 100)}%</strong>
                </div>
                <div className="cm-hairline-meter" aria-hidden="true">
                  <span style={{ transform: `scaleX(${item.weight})` }} />
                </div>
                <small>{item.note}</small>
              </div>
            ))}
          </div>
          <p className="cm-spread-note cm-mono">{active.spreadRole}</p>
        </div>
      </div>

      <p className="cm-stage-frame__note cm-tabular">
        {active.auditNote} · LME stocks (4,036 weekday rows) · Live OECD SDMX 2026-11
      </p>
    </div>
  );
}
