import { memo, useCallback, useId, useMemo, useState } from 'react';
import { Brain, Sparkles } from 'lucide-react';
import clsx from 'clsx';
import { useOptionalCuprumDockActions } from '../contexts/CuprumContext';
import { usePreferences } from '../contexts/PreferencesContext';
import {
  localizeDriverCategory,
  localizeExplainNotes,
  localizeFeatureDescription,
  localizeFeatureLabel,
  localizeHorizonLabel,
  localizeRecentBasis,
} from '../i18n/domain';
import type { LocaleFormatters } from '../i18n/format';
import type { Locale, TranslationKey } from '../i18n/translations';
import type { ExplainAttentionPoint, ExplainFeatureEntry, ExplainRecent, ExplainResponse, TFTAnalysisResponse } from '../types';
import { driverCategoryTone } from '../utils/driverCategories';

const ATTRIBUTION_COLORS = [
  '#e29a5f', // Copper (#1)
  '#6ea8fe', // Forecast Blue (#2)
  '#34d399', // Emerald (#3)
  '#a78bfa', // Violet (#4)
  '#94a3b8', // Slate (#5)
] as const;

/** Keep the newest encoder-window days visible when the window is longer. */
const ATTENTION_BAR_LIMIT = 60;
/** The Market drivers card shows five rows as well. */
const ENCODER_ENTRY_LIMIT = 5;
const PEAK_CHIP_LIMIT = 3;

const STAGE_WIDTH = 360;
const STAGE_HEIGHT = 96;
const WAVE_LEFT = 10;
const WAVE_RIGHT = 350;
const PEAK_Y = 12;
const BASELINE_Y = 88;

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** Five-session delta line; returns null (omitted) when the payload cannot back it. */
function recentLine(
  recent: ExplainRecent | undefined,
  locale: Locale,
  t: (k: TranslationKey, p?: Record<string, string | number>) => string,
  fmt: LocaleFormatters,
): string | null {
  if (!recent) return null;
  const basis = localizeRecentBasis(recent.basis, locale, t);
  if (recent.kind === 'pct') {
    const pct = finiteNumber(recent.change_pct);
    return pct === null ? null : t('focus.deltaOver', { value: fmt.pct(pct, 2, { signed: true, isRatio: false }), basis });
  }
  const change = finiteNumber(recent.change);
  return change === null ? null : t('focus.deltaOver', { value: fmt.num(change, 3, { signed: true }), basis });
}

function slotX(index: number, total: number): number {
  if (total <= 1) return (WAVE_LEFT + WAVE_RIGHT) / 2;
  return WAVE_LEFT + (index / (total - 1)) * (WAVE_RIGHT - WAVE_LEFT);
}

function buildSmoothPath(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return '';
  if (points.length === 1) return `M ${points[0].x.toFixed(1)},${points[0].y.toFixed(1)}`;
  let d = `M ${points[0].x.toFixed(1)},${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const curr = points[i];
    const next = points[i + 1];
    const midX = ((curr.x + next.x) / 2).toFixed(1);
    d += ` C ${midX},${curr.y.toFixed(1)} ${midX},${next.y.toFixed(1)} ${next.x.toFixed(1)},${next.y.toFixed(1)}`;
  }
  return d;
}

interface WavePoint {
  x: number;
  y: number;
  ratio: number;
}

interface WaveGeometry {
  pts: WavePoint[];
  curveLine: string;
  areaPath: string;
  uniformY: number;
}

interface PeakSession {
  index: number;
  date: string | null;
  weight: number;
}

/** Anthropic × Vercel × Linear proportional attribution ribbon + luminance-ranked rows. */
const VsnEncoderSection = memo(function VsnEncoderSection({
  topEncoder,
  maxEncoderWeight,
}: {
  topEncoder: ExplainFeatureEntry[];
  maxEncoderWeight: number;
}) {
  const { readyLocale, t, fmt } = usePreferences();
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const totalWeight = topEncoder.reduce((sum, entry) => sum + Math.max(0, finiteNumber(entry.weight) ?? 0), 0);

  return (
    <div className="cm-focus-vsn-list">
      <div className="cm-focus-vsn-list__head">
        <span>{t('focus.topSignals')}</span>
        <span className="cm-font-mono">{t('focus.topCount', { count: topEncoder.length })}</span>
      </div>

      {/* 100% Proportional Stacked Attribution Ribbon (Vercel / Linear DNA — zero speedometers) */}
      {totalWeight > 0 && (
        <div
          className="cm-attr-ribbon"
          role="group"
          aria-label={t('focus.ribbonAria')}
          data-testid="encoder-attribution-ribbon"
        >
          {topEncoder.map((entry, idx) => {
            const w = Math.max(0, finiteNumber(entry.weight) ?? 0);
            const sharePct = (w / totalWeight) * 100;
            if (sharePct <= 0.2) return null;
            const color = ATTRIBUTION_COLORS[idx % ATTRIBUTION_COLORS.length];
            return (
              <span
                key={`seg-${entry.feature || idx}`}
                className={clsx('cm-attr-ribbon__seg', hoveredIdx === idx && 'is-active', hoveredIdx !== null && hoveredIdx !== idx && 'is-dimmed')}
                style={{ flexGrow: sharePct, background: color }}
                title={`${localizeFeatureLabel(entry.feature, entry.label, readyLocale)}: ${fmt.pct(w, 1)}`}
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
              />
            );
          })}
        </div>
      )}

      {/* Full-row translucent fill bars (Anthropic Transformer Circuits DNA) */}
      <div className="cm-focus-vsn-rows">
        {topEncoder.map((entry, index) => {
          const weight = finiteNumber(entry.weight);
          const recent = recentLine(entry.recent, readyLocale, t, fmt);
          const color = ATTRIBUTION_COLORS[index % ATTRIBUTION_COLORS.length];
          const fillRatio = maxEncoderWeight > 0 && weight !== null ? Math.max(0, Math.min(1, weight / maxEncoderWeight)) : 0;
          return (
            <div
              key={entry.feature || index}
              className={clsx('cm-focus-vsn-row cm-attr-row', hoveredIdx === index && 'is-active')}
              onMouseEnter={() => setHoveredIdx(index)}
              onMouseLeave={() => setHoveredIdx(null)}
            >
              <span
                className="cm-attr-row__fill"
                aria-hidden="true"
                style={{ transform: `scaleX(${fillRatio})`, background: color }}
              />
              <div className="relative z-10 flex justify-between items-center gap-2">
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span className="cm-attr-dot" style={{ background: color }} aria-hidden="true" />
                  {entry.category && (
                    <span className={`text-[10px] px-1.5 py-0.5 rounded ${driverCategoryTone[entry.category] || driverCategoryTone.Other} font-medium tracking-wide shrink-0`}>
                      {localizeDriverCategory(entry.category, readyLocale, t)}
                    </span>
                  )}
                  <span className="text-xs text-[var(--cm-text)] min-w-0 flex-1 truncate" title={localizeFeatureDescription(entry.feature, entry.description, readyLocale) || localizeFeatureLabel(entry.feature, entry.label, readyLocale)}>
                    {localizeFeatureLabel(entry.feature, entry.label, readyLocale)}
                  </span>
                </div>
                <span className="text-xs font-mono text-[var(--cm-text)] shrink-0 cm-tabular">
                  {weight === null ? '—' : fmt.pct(weight, 1)}
                </span>
              </div>
              {recent && !(entry.category === 'Calendar' && finiteNumber(entry.recent?.change) === 0) && (
                <p className="relative z-10 mt-1 text-[11px] text-[var(--cm-muted)] font-mono cm-tabular">{recent}</p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
});

/** Static SVG wave & grid layer using non-scaling strokes so lines stay razor-sharp at any width. */
const AttentionWaveBackdrop = memo(function AttentionWaveBackdrop({
  uid,
  waveGeometry,
  peakIndexSet,
}: {
  uid: string;
  waveGeometry: WaveGeometry;
  peakIndexSet: Set<number>;
}) {
  return (
    <>
      <defs>
        <linearGradient id={`${uid}-wave`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--cm-copper)" stopOpacity="0.30" />
          <stop offset="55%" stopColor="var(--cm-forecast)" stopOpacity="0.16" />
          <stop offset="100%" stopColor="var(--cm-forecast)" stopOpacity="0.01" />
        </linearGradient>
        <linearGradient id={`${uid}-stroke`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="var(--cm-forecast)" stopOpacity="0.68" />
          <stop offset="65%" stopColor="var(--cm-forecast)" stopOpacity="0.90" />
          <stop offset="100%" stopColor="var(--cm-copper)" stopOpacity="1" />
        </linearGradient>
      </defs>

      {[0.25, 0.5, 0.75].map((q) => {
        const qx = WAVE_LEFT + (WAVE_RIGHT - WAVE_LEFT) * q;
        return (
          <line
            key={q}
            x1={qx}
            x2={qx}
            y1={PEAK_Y - 4}
            y2={BASELINE_Y}
            stroke="var(--cm-border)"
            strokeOpacity="0.35"
            strokeWidth="1"
            vectorEffect="non-scaling-stroke"
          />
        );
      })}

      <line
        x1={WAVE_LEFT}
        x2={WAVE_RIGHT}
        y1={waveGeometry.uniformY}
        y2={waveGeometry.uniformY}
        stroke="var(--cm-muted)"
        strokeDasharray="4 5"
        strokeOpacity="0.45"
        strokeWidth="1"
        vectorEffect="non-scaling-stroke"
      />
      <line
        x1={WAVE_LEFT}
        x2={WAVE_RIGHT}
        y1={BASELINE_Y}
        y2={BASELINE_Y}
        stroke="var(--cm-border)"
        strokeOpacity="0.85"
        strokeWidth="1"
        vectorEffect="non-scaling-stroke"
      />

      <path d={waveGeometry.areaPath} fill={`url(#${uid}-wave)`} />
      <path
        d={waveGeometry.curveLine}
        fill="none"
        stroke={`url(#${uid}-stroke)`}
        strokeWidth="1.75"
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />

      {waveGeometry.pts.map((pt, idx) => {
        const isPeak = peakIndexSet.has(idx);
        return (
          <line
            key={idx}
            x1={pt.x}
            x2={pt.x}
            y1={pt.y}
            y2={BASELINE_Y}
            stroke={isPeak ? 'var(--cm-copper)' : 'var(--cm-forecast)'}
            strokeOpacity={isPeak ? 0.85 : 0.28 + pt.ratio * 0.34}
            strokeWidth={isPeak ? 2.5 : 1.5}
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        );
      })}
    </>
  );
});

const AttentionHitBar = memo(function AttentionHitBar({
  index,
  date,
  label,
  heightPct,
  isSelected,
  onSelect,
  onStep,
}: {
  index: number;
  date: string;
  label: string;
  heightPct: number;
  isSelected: boolean;
  onSelect: (index: number) => void;
  onStep: (index: number, delta: number) => void;
}) {
  return (
    <span
      role="button"
      tabIndex={0}
      aria-label={label}
      aria-pressed={isSelected}
      data-active={isSelected ? 'true' : undefined}
      data-date={date}
      style={{ height: `${heightPct}%` }}
      data-testid="model-focus-attention"
      onMouseEnter={() => onSelect(index)}
      onFocus={() => onSelect(index)}
      onClick={() => onSelect(index)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          onStep(index, -1);
        } else if (e.key === 'ArrowRight') {
          e.preventDefault();
          onStep(index, 1);
        }
      }}
    />
  );
});

const AttentionProfileSection = memo(function AttentionProfileSection({
  uid,
  attentionBars,
  maxAttentionWeight,
  meanAttentionWeight,
  peakSessions,
  rankByIndex,
  waveGeometry,
  attentionHeading,
  stepDayNumber,
  windowStart,
  windowEnd,
}: {
  uid: string;
  attentionBars: ExplainAttentionPoint[];
  maxAttentionWeight: number;
  meanAttentionWeight: number;
  peakSessions: PeakSession[];
  rankByIndex: Map<number, number>;
  waveGeometry: WaveGeometry | null;
  attentionHeading: string;
  stepDayNumber: number | null;
  windowStart: string | null;
  windowEnd: string | null;
}) {
  const { readyLocale, t, fmt } = usePreferences();
  const dockActions = useOptionalCuprumDockActions();
  const [selectedSessionIdx, setSelectedSessionIdx] = useState<number | null>(null);
  const handleSelect = useCallback((index: number) => setSelectedSessionIdx(index), []);
  const handleStep = useCallback(
    (index: number, delta: number) =>
      setSelectedSessionIdx(Math.max(0, Math.min(attentionBars.length - 1, index + delta))),
    [attentionBars.length],
  );

  const peakIndexSet = useMemo(() => new Set(peakSessions.map((p) => p.index)), [peakSessions]);

  const defaultSessionIdx = peakSessions[0]?.index ?? Math.max(0, attentionBars.length - 1);
  const activeSessionIdx =
    selectedSessionIdx !== null && selectedSessionIdx >= 0 && selectedSessionIdx < attentionBars.length
      ? selectedSessionIdx
      : defaultSessionIdx;
  const activeSession: ExplainAttentionPoint | undefined = attentionBars[activeSessionIdx];
  const activeSessionWeight = finiteNumber(activeSession?.weight) ?? 0;
  const activeSessionRank = rankByIndex.get(activeSessionIdx) ?? 1;
  const activeSessionOffset = attentionBars.length - 1 - activeSessionIdx;
  const activeRelativeMultiple = meanAttentionWeight > 0 ? activeSessionWeight / meanAttentionWeight : 1;
  const activePt = waveGeometry?.pts[activeSessionIdx];

  return (
    <div className="cm-focus-attention-shell">
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-[var(--cm-text)] uppercase tracking-widest font-medium">{attentionHeading}</p>
          <span className="text-xs font-mono text-[var(--cm-copper)]">
            {t('focus.lookbackCount', { count: attentionBars.length })}
          </span>
        </div>
        <p className="text-xs text-[var(--cm-muted)] leading-relaxed">
          {t('focus.attentionDesc')}
          {windowStart && windowEnd ? ` (${windowStart} ${t('common.to')} ${windowEnd}).` : '.'}
        </p>
      </div>

      <div
        className="cm-focus-attention-stage"
        onMouseLeave={() => setSelectedSessionIdx(null)}
      >
        {waveGeometry && (
          <svg
            viewBox={`0 0 ${STAGE_WIDTH} ${STAGE_HEIGHT}`}
            preserveAspectRatio="none"
            className="cm-focus-attention-svg"
            aria-hidden="true"
          >
            <AttentionWaveBackdrop
              uid={uid}
              waveGeometry={waveGeometry}
              peakIndexSet={peakIndexSet}
            />
            {activePt && (
              <g>
                <line
                  x1={activePt.x}
                  x2={activePt.x}
                  y1={activePt.y}
                  y2={BASELINE_Y}
                  stroke="#f7dcb8"
                  strokeOpacity="0.98"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={activePt.x}
                  x2={activePt.x}
                  y1="6"
                  y2={BASELINE_Y + 4}
                  stroke="#f7dcb8"
                  strokeOpacity="0.45"
                  strokeWidth="1"
                  strokeDasharray="3 4"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            )}
          </svg>
        )}

        {/* Crisp HTML circular markers (never distorted by SVG horizontal stretch) */}
        {waveGeometry &&
          waveGeometry.pts.map((pt, idx) =>
            peakIndexSet.has(idx) && idx !== activeSessionIdx ? (
              <span
                key={`peak-dot-${idx}`}
                aria-hidden="true"
                className="pointer-events-none absolute h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#dda174]/90"
                style={{
                  left: `${(pt.x / STAGE_WIDTH) * 100}%`,
                  top: `${(pt.y / STAGE_HEIGHT) * 100}%`,
                }}
              />
            ) : null,
          )}
        {activePt && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#f7dcb8] bg-[var(--cm-bg)] shadow-[0_0_8px_rgba(247,220,184,0.45)]"
            style={{
              left: `${(activePt.x / STAGE_WIDTH) * 100}%`,
              top: `${(activePt.y / STAGE_HEIGHT) * 100}%`,
            }}
          />
        )}

        <div className="cm-model-focus-attention" role="group" aria-label={t('focus.sessionsAria')}>
          {attentionBars.map((point, index) => {
            const weight = finiteNumber(point?.weight) ?? 0;
            const ratio = maxAttentionWeight > 0 ? weight / maxAttentionWeight : 0;
            return (
              <AttentionHitBar
                key={`${point?.date ?? 'day'}-${index}`}
                index={index}
                date={point?.date ?? ''}
                label={`${point?.date ?? '—'}: ${fmt.pct(weight, 1)}`}
                heightPct={Math.max(2, ratio * 100)}
                isSelected={index === activeSessionIdx}
                onSelect={handleSelect}
                onStep={handleStep}
              />
            );
          })}
        </div>
      </div>

      {/* Crisp native HTML axis footer (zero SVG stretch distortion) */}
      <div className="flex items-center justify-between px-1 text-[11px] font-mono text-slate-400 cm-tabular" aria-hidden="true">
        <span>{windowStart || `-${attentionBars.length}${t('chart.daySuffix')}`}</span>
        <span className="tracking-wider uppercase text-slate-500">{t('focus.average')}</span>
        <span className="font-semibold text-[#dda174]">{stepDayNumber ? t('focus.dayNum', { day: stepDayNumber }) : t('chart.horizonChart')}</span>
      </div>

      {peakSessions.length > 0 && (
        <div className="cm-focus-peak-strip" role="group" aria-label={t('focus.peakAria')}>
          <span className="text-xs font-mono uppercase tracking-wider text-slate-400 mr-1">
            {t('focus.topDates')}
          </span>
          {peakSessions.map((peak, idx) => {
            const isSelected = peak.index === activeSessionIdx;
            return (
              <button
                key={`${peak.date ?? 'peak'}-${peak.index}`}
                type="button"
                className="cm-focus-peak-chip"
                aria-pressed={isSelected}
                onMouseEnter={() => setSelectedSessionIdx(peak.index)}
                onFocus={() => setSelectedSessionIdx(peak.index)}
                onClick={() => setSelectedSessionIdx(peak.index)}
              >
                <b>#{idx + 1}</b>
                <span>{peak.date ?? t('focus.dayNum', { day: peak.index + 1 })}</span>
                <span>{fmt.pct(peak.weight, 1)}</span>
              </button>
            );
          })}
        </div>
      )}

      <div
        className="cm-focus-template-card cm-focus-template-card--forecast"
        role="status"
        aria-live="polite"
        data-testid="model-focus-attention-card"
      >
        <div className="cm-focus-attention-readout">
          <div className="cm-focus-attention-readout__id">
            <span className="cm-focus-attention-readout__rank">
              {activeSessionRank <= PEAK_CHIP_LIMIT ? t('focus.peakRank', { rank: activeSessionRank }) : `#${activeSessionRank} / ${attentionBars.length}`}
            </span>
            <strong>{activeSession?.date ?? t('focus.sessionNum', { num: activeSessionIdx + 1 })}</strong>
            <code className="cm-focus-template-code">
              {activeSessionOffset === 0 ? 'T-0' : `T-${activeSessionOffset}${readyLocale === 'tr' ? 'G' : 'D'}`}
            </code>
          </div>
          <div className="cm-focus-attention-readout__stats">
            <span>
              <small>{t('focus.share')}</small>
              <strong>{fmt.pct(activeSessionWeight, 1)}</strong>
            </span>
            <span>
              <small>{t('focus.vsAvg')}</small>
              <strong>{fmt.mult(activeRelativeMultiple, 2)}</strong>
            </span>
            {activeSession?.date && dockActions && (
              <button
                type="button"
                className="cm-focus-cuprum-btn"
                data-testid="ask-cuprum-memory-btn"
                aria-label={`${t('focus.askCuprumDate')}: ${activeSession.date}`}
                onClick={() => dockActions.openTopic(`memory:${activeSession.date}`)}
              >
                <Sparkles size={12} aria-hidden="true" />
                <span>{t('focus.askCuprum')}</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
});

/**
 * Raw TFT-ASRO model focus for the latest forecast: top VSN encoder features
 * with their recent five-session delta and the encoder-window attention profile.
 * `data === null` is the normal "not built yet" state;
 * `error` carries the load failure when one occurred.
 */
function dirMeta(value: number | null | undefined, threshold = 0.0005): { glyph: string; tone: string } {
  if (typeof value !== 'number' || !Number.isFinite(value)) return { glyph: '—', tone: 'is-flat' };
  if (value > threshold) return { glyph: '▲', tone: 'is-bull' };
  if (value < -threshold) return { glyph: '▼', tone: 'is-bear' };
  return { glyph: '■', tone: 'is-flat' };
}

/** Compact non-causal 5D ensemble consensus, Vol-Regime gate & financial/physical pillar strip. */
const EnsembleRegimeStrip = memo(function EnsembleRegimeStrip({
  tftAnalysis,
}: {
  tftAnalysis: TFTAnalysisResponse;
}) {
  const { t, fmt } = usePreferences();
  const diag =
    tftAnalysis.model_diagnostics ??
    tftAnalysis.weekly_forecast?.model_diagnostics ??
    tftAnalysis.prediction?.model_diagnostics ??
    null;
  const tac =
    tftAnalysis.tactical_5d ??
    tftAnalysis.weekly_forecast?.tactical_5d ??
    tftAnalysis.prediction?.tactical_5d ??
    null;

  const gate = diag?.vol_regime_gate ?? null;
  const gatePct = finiteNumber(gate?.gate_high_vol_pct) ?? (finiteNumber(gate?.gate_high_vol) !== null ? (gate!.gate_high_vol! * 100) : null);
  const branchText =
    gate?.enabled && gatePct !== null
      ? gate.active_branch === 'high_vol_mean_reversion'
        ? t('focus.branchHighVol', { pct: fmt.int(Math.round(gatePct)) })
        : gate.active_branch === 'low_vol_miners_spread'
          ? t('focus.branchLowVol', { pct: fmt.int(Math.round(100 - gatePct)) })
          : t('focus.branchBalanced', { pct: fmt.int(Math.round(gatePct)) })
      : null;

  const familyItems: Array<{ label: string; value: number | null | undefined }> = [];
  if (finiteNumber(diag?.tft_raw_return) !== null) familyItems.push({ label: t('focus.familyTft'), value: diag?.tft_raw_return });
  if (finiteNumber(diag?.ridge_return) !== null) familyItems.push({ label: t('focus.familyRidge'), value: diag?.ridge_return });
  if (finiteNumber(diag?.chronos_return) !== null) familyItems.push({ label: t('focus.familyChronos'), value: diag?.chronos_return });

  const zDir = finiteNumber(tac?.z_dir);
  const zPhys = finiteNumber(tac?.z_phys);
  const hasPillar = zDir !== null || zPhys !== null;

  if (!branchText && familyItems.length === 0 && !hasPillar) return null;

  return (
    <div
      className="cm-xai-context-strip"
      role="group"
      aria-label={t('focus.ensembleEyebrow')}
      data-testid="xai-ensemble-context-strip"
    >
      {branchText && (
        <div className="cm-xai-context-item">
          <span className="cm-xai-context-item__label">{t('focus.regimeGate')}</span>
          <div className="cm-xai-context-pills">
            <span className="cm-xai-dir-pill">{branchText}</span>
          </div>
        </div>
      )}
      {familyItems.length > 0 && (
        <div className="cm-xai-context-item">
          <span className="cm-xai-context-item__label">{t('focus.familyConsensus')}</span>
          <div className="cm-xai-context-pills">
            {familyItems.map((fam) => {
              const meta = dirMeta(fam.value, 0.0005);
              return (
                <span key={fam.label} className={clsx('cm-xai-dir-pill', meta.tone)}>
                  <span aria-hidden="true">{meta.glyph}</span>
                  <span>{fam.label}</span>
                </span>
              );
            })}
          </div>
        </div>
      )}
      {hasPillar && (
        <div className="cm-xai-context-item">
          <span className="cm-xai-context-item__label">{t('focus.pillarTension')}</span>
          <div className="cm-xai-context-pills">
            {zDir !== null && (
              <span className={clsx('cm-xai-dir-pill', dirMeta(zDir, 0.05).tone)}>
                <span aria-hidden="true">{dirMeta(zDir, 0.05).glyph}</span>
                <span>{t('focus.pillarFin')}</span>
              </span>
            )}
            {zPhys !== null && (
              <span className={clsx('cm-xai-dir-pill', dirMeta(zPhys, 0.05).tone)}>
                <span aria-hidden="true">{dirMeta(zPhys, 0.05).glyph}</span>
                <span>{t('focus.pillarPhys')}</span>
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
});

export const ModelFocusPanel = memo(function ModelFocusPanel({
  data,
  error,
  tftAnalysis,
}: {
  data: ExplainResponse | null;
  error?: string | null;
  tftAnalysis?: TFTAnalysisResponse | null;
}) {
  const { readyLocale, t } = usePreferences();
  const uid = useId().replace(/:/g, '');

  const topEncoder = useMemo(() => {
    const entries = Array.isArray(data?.variable_selection?.encoder)
      ? data.variable_selection.encoder.filter((entry) => entry && typeof entry === 'object')
      : [];
    const marketEntries = entries.filter(
      (entry) => entry.category !== 'Calendar' && String(entry.feature || '').toLowerCase() !== 'day_of_week',
    );
    return (marketEntries.length > 0 ? marketEntries : entries).slice(0, ENCODER_ENTRY_LIMIT);
  }, [data?.variable_selection?.encoder]);

  const attentionBars = useMemo(
    () => (Array.isArray(data?.attention?.series) ? data.attention.series : []).slice(-ATTENTION_BAR_LIMIT),
    [data?.attention?.series],
  );
  const maxEncoderWeight = topEncoder.reduce((max, entry) => Math.max(max, finiteNumber(entry.weight) ?? 0), 0);
  const maxAttentionWeight = attentionBars.reduce((max, point) => Math.max(max, finiteNumber(point?.weight) ?? 0), 0);
  const totalAttentionWeight = attentionBars.reduce((sum, point) => sum + (finiteNumber(point?.weight) ?? 0), 0);
  const meanAttentionWeight = attentionBars.length > 0 ? (totalAttentionWeight > 0 ? totalAttentionWeight / attentionBars.length : 1 / attentionBars.length) : 0;

  const rankedSessions = useMemo(() => {
    return attentionBars
      .map((point, index) => ({
        index,
        date: point?.date ?? null,
        weight: finiteNumber(point?.weight) ?? 0,
      }))
      .sort((a, b) => b.weight - a.weight || b.index - a.index);
  }, [attentionBars]);

  const peakSessions = useMemo(() => rankedSessions.slice(0, PEAK_CHIP_LIMIT), [rankedSessions]);
  const rankByIndex = useMemo(() => {
    const map = new Map<number, number>();
    rankedSessions.forEach((item, rankIdx) => map.set(item.index, rankIdx + 1));
    return map;
  }, [rankedSessions]);

  const waveGeometry = useMemo<WaveGeometry | null>(() => {
    if (attentionBars.length === 0) return null;
    const pts: WavePoint[] = [];
    const spanY = BASELINE_Y - PEAK_Y;
    for (let i = 0; i < attentionBars.length; i += 1) {
      const weight = finiteNumber(attentionBars[i]?.weight) ?? 0;
      const ratio = maxAttentionWeight > 0 ? Math.max(0, Math.min(1, weight / maxAttentionWeight)) : 0;
      const x = slotX(i, attentionBars.length);
      const barH = 3 + ratio * (spanY - 3);
      pts.push({ x, y: BASELINE_Y - barH, ratio });
    }
    const curveLine = buildSmoothPath(pts);
    const first = pts[0];
    const last = pts[pts.length - 1];
    const areaPath = `${curveLine} L ${last.x.toFixed(1)},${BASELINE_Y} L ${first.x.toFixed(1)},${BASELINE_Y} Z`;
    const meanRatio = maxAttentionWeight > 0 ? Math.max(0, Math.min(1, meanAttentionWeight / maxAttentionWeight)) : 0;
    const uniformY = BASELINE_Y - (3 + meanRatio * (spanY - 3));
    return { pts, curveLine, areaPath, uniformY };
  }, [attentionBars, maxAttentionWeight, meanAttentionWeight]);

  if (!data || (topEncoder.length === 0 && attentionBars.length === 0)) {
    return (
      <div className="flex flex-col items-center justify-center py-8 text-center gap-2" role={error ? 'alert' : 'status'}>
        <Brain size={24} className="text-[var(--cm-muted)]" aria-hidden="true" />
        <p className="text-xs text-[var(--cm-muted)]">{error ? t('focus.error') : t('focus.empty')}</p>
        {error && <p className="text-xs text-[var(--cm-muted)] break-words max-w-full">{error}</p>}
      </div>
    );
  }

  const notes = localizeExplainNotes(typeof data.notes === 'string' ? data.notes : '', readyLocale, t);
  const referenceDate = typeof data.reference_price_date === 'string' ? data.reference_price_date : '';
  const horizonLabel = localizeHorizonLabel(typeof data.horizon?.label === 'string' ? data.horizon.label : '', readyLocale);
  // The explain payload states which forecast day the attention series belongs
  // to; older payloads without `step` fall back to a horizon-less heading.
  const horizonIndex = finiteNumber(data.attention?.step?.horizon_index);
  const stepDayNumber = Number.isInteger(horizonIndex) && (horizonIndex as number) >= 0 ? (horizonIndex as number) + 1 : null;
  const attentionHeading =
    stepDayNumber !== null
      ? t('focus.recentMemoryDay', { day: stepDayNumber })
      : t('focus.recentMemory');

  const windowStart = data.attention?.window?.start || attentionBars[0]?.date || null;
  const windowEnd = data.attention?.window?.end || attentionBars[attentionBars.length - 1]?.date || null;

  return (
    <div className="space-y-3 cm-focus-compact">
      {tftAnalysis && <EnsembleRegimeStrip tftAnalysis={tftAnalysis} />}

      {topEncoder.length > 0 && (
        <VsnEncoderSection topEncoder={topEncoder} maxEncoderWeight={maxEncoderWeight} />
      )}

      {attentionBars.length > 0 && (
        <AttentionProfileSection
          uid={uid}
          attentionBars={attentionBars}
          maxAttentionWeight={maxAttentionWeight}
          meanAttentionWeight={meanAttentionWeight}
          peakSessions={peakSessions}
          rankByIndex={rankByIndex}
          waveGeometry={waveGeometry}
          attentionHeading={attentionHeading}
          stepDayNumber={stepDayNumber}
          windowStart={windowStart}
          windowEnd={windowEnd}
        />
      )}

      {(referenceDate || notes) && (
        <div className="cm-focus-meta-footer">
          {referenceDate && (
            <p className="cm-chart-note">
              {horizonLabel
                ? t('focus.refPredicts', { date: referenceDate, horizon: horizonLabel })
                : t('focus.refOnly', { date: referenceDate })}
            </p>
          )}
          {notes && <p className="cm-chart-note">{notes}</p>}
        </div>
      )}
    </div>
  );
});


