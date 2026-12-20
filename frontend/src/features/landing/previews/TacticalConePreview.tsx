import { useMemo, useState } from 'react';
import { usePreferences } from '../../../contexts/PreferencesContext';
import { TACTICAL_REGIMES, type TacticalRegimeKey } from '../preview-data';

const W = 520;
const H = 204;
const PX = 46;
const PY = 20;

export function TacticalConePreview() {
  const { t, fmt } = usePreferences();
  const [regime, setRegime] = useState<TacticalRegimeKey>('calm');
  const data = TACTICAL_REGIMES[regime];
  const regimeLabel = t(`preview.cone.${regime}.label`);
  const regimeBadge = t(`preview.cone.${regime}.badge`);
  const regimeBarrier = t(`preview.cone.${regime}.barrier`);
  const regimeSummary = t(`preview.cone.${regime}.summary`);

  const invVal = Number(data.invalidationLevel.replace(/[^0-9.]/g, ''));

  const geom = useMemo(() => {
    // Shared Y domain so toggling Calm vs Stress visibly widens the downside band.
    const minVal = 4.26;
    const maxVal = 4.90;
    const xOf = (i: number) => PX + (i / (data.cone.length - 1)) * (W - PX * 2);
    const yOf = (v: number) => PY + (1 - (v - minVal) / (maxVal - minVal)) * (H - PY * 2);

    const band = (hi: 'q90' | 'q75', lo: 'q10' | 'q25') => {
      const upper = data.cone
        .map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(p[hi]).toFixed(1)}`)
        .join(' ');
      const lower = [...data.cone]
        .reverse()
        .map((p, ri) => `L${xOf(data.cone.length - 1 - ri).toFixed(1)},${yOf(p[lo]).toFixed(1)}`)
        .join(' ');
      return `${upper} ${lower} Z`;
    };

    const median = data.cone
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(p.q50).toFixed(1)}`)
      .join(' ');

    const invY = yOf(invVal);
    const ticks = [4.30, 4.45, 4.60, 4.75, 4.90].map(v => ({ y: yOf(v), label: fmt.price(v, 2) }));

    return {
      outer: band('q90', 'q10'),
      inner: band('q75', 'q25'),
      median,
      invY,
      ticks,
      xLabels: data.cone.map((p, i) => ({ x: xOf(i), label: p.step })),
      spotY: yOf(4.62),
    };
  }, [data, invVal, fmt]);

  const uncondFormatted = fmt.pct(data.expectedUncondPct, 2, { signed: true, isRatio: false });

  return (
    <div className="cm-stage-frame">
      <div className="cm-stage-frame__head">
        <div className="cm-stage-frame__title">
          <span className="cm-micro-label">{t('preview.cone.kicker')}</span>
          <h3>{regimeBadge}</h3>
        </div>
        <span className="cm-fixture-label">{t('preview.illustrativeFixture')}</span>
      </div>

      <div className="cm-hairline-tabs" role="tablist" aria-label={t('preview.cone.regimeAria')}>
        {(['calm', 'stress'] as const).map(key => {
          const active = key === regime;
          return (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={active}
              className={`cm-hairline-tab${active ? ' is-active' : ''}`}
              onClick={() => setRegime(key)}
            >
              {t(`preview.cone.${key}.label`)}
            </button>
          );
        })}
      </div>

      <div className="cm-stage-chart">
        <svg
          className="cm-cone-svg"
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={t('preview.cone.svgAria', { label: regimeLabel })}
        >
          <title>{t('preview.cone.svgTitle', { label: regimeLabel })}</title>
          {geom.ticks.map(tk => (
            <g key={tk.label}>
              <line x1={PX} x2={W - PX} y1={tk.y} y2={tk.y} stroke="rgba(255,255,255,0.06)" />
              <text x={PX - 8} y={tk.y + 4} textAnchor="end" fill="#8e9bb0" fontSize="10" className="cm-tabular">
                {tk.label}
              </text>
            </g>
          ))}
          <line x1={PX} x2={W - PX} y1={geom.spotY} y2={geom.spotY} stroke="rgba(226,154,95,0.34)" strokeDasharray="3 3" />
          <line
            x1={PX}
            x2={W - PX}
            y1={geom.invY}
            y2={geom.invY}
            stroke="rgba(244,114,134,0.72)"
            strokeDasharray="5 4"
            strokeWidth="1.2"
          />
          <path d={geom.outer} fill={regime === 'stress' ? 'rgba(244,114,134,0.12)' : 'rgba(110,168,254,0.13)'} />
          <path d={geom.inner} fill={regime === 'stress' ? 'rgba(244,114,134,0.20)' : 'rgba(110,168,254,0.24)'} />
          <path
            d={geom.median}
            fill="none"
            stroke={regime === 'stress' ? '#f47286' : '#6ea8fe'}
            strokeWidth="2"
            strokeLinecap="round"
          />
          {geom.xLabels.map(lbl => (
            <text key={lbl.label} x={lbl.x} y={H - 4} textAnchor="middle" fill="#8e9bb0" fontSize="10" className="cm-tabular">
              {lbl.label}
            </text>
          ))}
          <text x={W - PX} y={geom.invY - 5} textAnchor="end" fill="#f47286" fontSize="9.5" className="cm-tabular">
            {regimeBarrier} · {fmt.price(invVal, 2)}
          </text>
        </svg>
      </div>

      <dl className="cm-ledger-rows">
        <div>
          <dt>{t('preview.cone.breakout')}</dt>
          <dd className="cm-tabular">{fmt.pct(data.pBreakout, 0, { isRatio: false })}</dd>
        </div>
        <div>
          <dt>{t('preview.cone.condBullBear')}</dt>
          <dd className="cm-tabular">
            {fmt.pct(data.condBullPct, 2, { signed: true, isRatio: false })} / {fmt.pct(-data.condBearPct, 2, { signed: true, isRatio: false })}
          </dd>
        </div>
        <div>
          <dt>{t('preview.cone.uncondEr')}</dt>
          <dd className={`cm-tabular ${data.expectedUncondPct >= 0 ? 'cm-text-pos' : 'cm-text-neg'}`}>
            {uncondFormatted}
          </dd>
        </div>
        <div>
          <dt>{t('preview.cone.cqrK80')}</dt>
          <dd className="cm-tabular">
            {fmt.mult(data.k80Lo, 2)} / {fmt.mult(data.k80Hi, 2)}
          </dd>
        </div>
      </dl>

      <p className="cm-stage-frame__note">
        <span className="cm-mono">skew_tilt {fmt.num(data.skewTilt, 2, { signed: true })}</span>
        {' · '}
        {regimeSummary}
      </p>
    </div>
  );
}
