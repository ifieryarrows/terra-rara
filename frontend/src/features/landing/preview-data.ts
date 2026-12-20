/**
 * Deterministic landing fixtures and verified empirical audit metrics.
 *
 * Strictly zero network/API calls on `/`. Every illustrative UI fixture is
 * surfaced with an explicit "Illustrative preview" badge, while benchmark
 * figures come directly from README.md and docs/model-architecture.md.
 */

export type HorizonKey = '5D' | '20D' | '60D' | '120D';
export type StructuralHorizonKey = '20D' | '60D' | '120D';
export type TacticalRegimeKey = 'calm' | 'stress';
export type CuprumMoodKey = 'bull' | 'neutral' | 'bear';

export interface QuantilePoint {
  step: string;
  q10: number;
  q25: number;
  q50: number;
  q75: number;
  q90: number;
}

export interface HeroHorizonFixture {
  key: HorizonKey;
  label: string;
  engine: string;
  calibration: string;
  spot: number;
  history: number[];
  forecast: QuantilePoint[];
  medianReturn: string;
  band80: string;
  targetZone: string;
  invalidation: string;
  regimeTag: string;
  regimeTone: 'positive' | 'neutral' | 'copper';
  drivers: readonly string[];
}

export const HERO_HORIZONS: Record<HorizonKey, HeroHorizonFixture> = {
  '5D': {
    key: '5D',
    label: '5D Tactical',
    engine: '3-Seed TFT-ASRO + Chronos-2 (w=0.25)',
    calibration: 'RSS 7 quantiles · Asymmetric Split CQR',
    spot: 4.62,
    history: [4.46, 4.49, 4.48, 4.51, 4.50, 4.54, 4.53, 4.56, 4.55, 4.59, 4.58, 4.62],
    forecast: [
      { step: 'T+1', q10: 4.56, q25: 4.59, q50: 4.63, q75: 4.66, q90: 4.70 },
      { step: 'T+2', q10: 4.54, q25: 4.59, q50: 4.64, q75: 4.69, q90: 4.74 },
      { step: 'T+3', q10: 4.53, q25: 4.59, q50: 4.65, q75: 4.71, q90: 4.77 },
      { step: 'T+4', q10: 4.52, q25: 4.59, q50: 4.66, q75: 4.73, q90: 4.79 },
      { step: 'T+5', q10: 4.53, q25: 4.60, q50: 4.67, q75: 4.74, q90: 4.81 },
    ],
    medianReturn: '+1.08%',
    band80: '[−1.95%, +4.11%]',
    targetZone: '$4.67 – $4.74',
    invalidation: '$4.51',
    regimeTag: 'Constructive Skew',
    regimeTone: 'positive',
    drivers: ['HG=F_ret5', 'close_sma_20_ratio', 'theta_5d_prior', 'macro_fair_value_zscore'],
  },
  '20D': {
    key: '20D',
    label: '20D',
    engine: 'TabM 50% · LightGBM 20% · RidgeCV 30%',
    calibration: 'Gated Split-CQR · Leading physical + FX',
    spot: 4.62,
    history: [4.38, 4.41, 4.45, 4.42, 4.48, 4.50, 4.47, 4.53, 4.56, 4.54, 4.59, 4.62],
    forecast: [
      { step: 'W1', q10: 4.54, q25: 4.59, q50: 4.65, q75: 4.71, q90: 4.76 },
      { step: 'W2', q10: 4.51, q25: 4.59, q50: 4.68, q75: 4.76, q90: 4.83 },
      { step: 'W3', q10: 4.49, q25: 4.60, q50: 4.71, q75: 4.81, q90: 4.90 },
      { step: 'W4', q10: 4.48, q25: 4.61, q50: 4.74, q75: 4.85, q90: 4.96 },
    ],
    medianReturn: '+2.60%',
    band80: '[−3.03%, +7.36%]',
    targetZone: '$4.74 – $4.85',
    invalidation: '$4.46',
    regimeTag: 'Arb-Supported',
    regimeTone: 'positive',
    drivers: ['COMEX–LME arb', 'EWY / HG ratio', 'AUDUSD / HG', 'SI / HG'],
  },
  '60D': {
    key: '60D',
    label: '60D',
    engine: 'TabM 30% · LightGBM 55% · Theta 15%',
    calibration: 'Gated Split-CQR · Physical & macro cycle',
    spot: 4.62,
    history: [4.22, 4.28, 4.35, 4.31, 4.40, 4.44, 4.39, 4.48, 4.52, 4.55, 4.58, 4.62],
    forecast: [
      { step: 'M1', q10: 4.49, q25: 4.59, q50: 4.69, q75: 4.80, q90: 4.90 },
      { step: 'M2', q10: 4.44, q25: 4.60, q50: 4.76, q75: 4.93, q90: 5.07 },
      { step: 'M3', q10: 4.41, q25: 4.62, q50: 4.84, q75: 5.06, q90: 5.23 },
    ],
    medianReturn: '+4.76%',
    band80: '[−4.55%, +13.20%]',
    targetZone: '$4.84 – $5.06',
    invalidation: '$4.38',
    regimeTag: 'Tight Inventory',
    regimeTone: 'copper',
    drivers: ['LME scarcity', 'Cash–3M (+1)', 'Real yield', 'season_sin'],
  },
  '120D': {
    key: '120D',
    label: '120D',
    engine: 'TabM 35% · LightGBM 35% · RidgeCV 30%',
    calibration: 'Gated Split-CQR · Live OECD SDMX CLI',
    spot: 4.62,
    history: [4.08, 4.16, 4.12, 4.25, 4.31, 4.28, 4.39, 4.45, 4.42, 4.51, 4.57, 4.62],
    forecast: [
      { step: 'M1', q10: 4.47, q25: 4.59, q50: 4.70, q75: 4.83, q90: 4.95 },
      { step: 'M2', q10: 4.41, q25: 4.61, q50: 4.79, q75: 4.99, q90: 5.16 },
      { step: 'M4', q10: 4.35, q25: 4.64, q50: 4.88, q75: 5.16, q90: 5.38 },
      { step: 'M6', q10: 4.30, q25: 4.67, q50: 4.96, q75: 5.29, q90: 5.53 },
    ],
    medianReturn: '+7.36%',
    band80: '[−6.93%, +19.70%]',
    targetZone: '$4.96 – $5.29',
    invalidation: '$4.27',
    regimeTag: 'Cycle Expansion',
    regimeTone: 'positive',
    drivers: ['OECD SDMX CLI', 'Fed liquidity', 'NFCI', 'SMH / EWY'],
  },
};

export const HERO_HORIZON_ORDER: readonly HorizonKey[] = ['5D', '20D', '60D', '120D'];

export interface TacticalRegimeFixture {
  key: TacticalRegimeKey;
  label: string;
  stressBadge: string;
  stressMultiplier: number;
  skewTilt: number;
  k80Lo: number;
  k80Hi: number;
  pBreakout: number;
  pBullCond: number;
  pBearCond: number;
  condBullPct: number;
  condBearPct: number;
  expectedUncondPct: number;
  invalidationLevel: string;
  invalidationMult: string;
  cone: QuantilePoint[];
  summary: string;
}

export const TACTICAL_REGIMES: Record<TacticalRegimeKey, TacticalRegimeFixture> = {
  calm: {
    key: 'calm',
    label: 'Calm (0.85×)',
    stressBadge: 'EWMA-0.94 + HAR-YZ · Calm Regime',
    stressMultiplier: 0.85,
    skewTilt: 0.18,
    k80Lo: 0.92,
    k80Hi: 1.14,
    pBreakout: 44,
    pBullCond: 58,
    pBearCond: 42,
    condBullPct: 2.35,
    condBearPct: 1.80,
    expectedUncondPct: 0.27,
    invalidationLevel: '$4.52',
    invalidationMult: '1.05× barrier',
    cone: [
      { step: 'T+0', q10: 4.62, q25: 4.62, q50: 4.62, q75: 4.62, q90: 4.62 },
      { step: 'T+1', q10: 4.58, q25: 4.60, q50: 4.63, q75: 4.65, q90: 4.68 },
      { step: 'T+2', q10: 4.56, q25: 4.60, q50: 4.64, q75: 4.68, q90: 4.72 },
      { step: 'T+3', q10: 4.55, q25: 4.60, q50: 4.65, q75: 4.70, q90: 4.75 },
      { step: 'T+4', q10: 4.54, q25: 4.60, q50: 4.66, q75: 4.72, q90: 4.78 },
      { step: 'T+5', q10: 4.54, q25: 4.61, q50: 4.67, q75: 4.74, q90: 4.80 },
    ],
    summary: 'Low realized quarticity compresses lower-tail CQR scaling while keeping upside breakout convexity intact.',
  },
  stress: {
    key: 'stress',
    label: 'Stress Spike (1.45× HAR-YZ-Rough)',
    stressBadge: 'HAR-YZ-Rough · High Stress',
    stressMultiplier: 1.45,
    skewTilt: -0.34,
    k80Lo: 1.38,
    k80Hi: 1.06,
    pBreakout: 71,
    pBullCond: 46,
    pBearCond: 54,
    condBullPct: 3.90,
    condBearPct: 4.35,
    expectedUncondPct: -0.39,
    invalidationLevel: '$4.41',
    invalidationMult: '1.05× barrier',
    cone: [
      { step: 'T+0', q10: 4.62, q25: 4.62, q50: 4.62, q75: 4.62, q90: 4.62 },
      { step: 'T+1', q10: 4.50, q25: 4.56, q50: 4.61, q75: 4.66, q90: 4.71 },
      { step: 'T+2', q10: 4.44, q25: 4.53, q50: 4.60, q75: 4.68, q90: 4.75 },
      { step: 'T+3', q10: 4.39, q25: 4.51, q50: 4.60, q75: 4.70, q90: 4.79 },
      { step: 'T+4', q10: 4.35, q25: 4.49, q50: 4.59, q75: 4.71, q90: 4.82 },
      { step: 'T+5', q10: 4.31, q25: 4.47, q50: 4.58, q75: 4.72, q90: 4.85 },
    ],
    summary: 'Asymmetric Split CQR widens the downside band via k_80_lo = 1.38× as overnight gaps lift HAR-YZ-Rough variance.',
  },
};

export interface CommitteeWeight {
  model: string;
  weight: number;
  note: string;
}

export interface RadarPillarPoint {
  label: string;
  shortLabel: string;
  score: number;
  note: string;
}

export interface StructuralCommitteeFixture {
  key: StructuralHorizonKey;
  label: string;
  window: string;
  weights: CommitteeWeight[];
  spreadRole: string;
  radar: readonly RadarPillarPoint[];
  compositeScore: number;
  auditNote: string;
}

export const STRUCTURAL_COMMITTEES: Record<StructuralHorizonKey, StructuralCommitteeFixture> = {
  '20D': {
    key: '20D',
    label: '20D · 1 Month',
    window: '4-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.50, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.20, note: 'Fold-causal MRMR tree leg' },
      { model: 'RidgeCV / Theta', weight: 0.30, note: 'RidgeCV 30% macro anchor' },
    ],
    spreadRole: 'Cash–3M transition (−1 on 5D → +1 on 60D–120D)',
    compositeScore: 68,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 72, note: 'Price above 20D mean' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 61, note: 'Mild real-yield drag' },
      { label: 'China Demand', shortLabel: 'China', score: 64, note: 'EWY / HG constructive' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 78, note: 'COMEX–LME arb lead' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 66, note: '4,036 weekday LME rows' },
    ],
    auditNote: '17/25 non-overlapping slices · Gate 85.6 (0 warns)',
  },
  '60D': {
    key: '60D',
    label: '60D · 1 Quarter',
    window: '12-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.30, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.55, note: 'Dominant nonlinear regime leg' },
      { model: 'RidgeCV / Theta', weight: 0.15, note: 'Theta 15% damped trend (φ=0.90)' },
    ],
    spreadRole: 'Cash–3M Spread: +1 (tight physical carry)',
    compositeScore: 73,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 69, note: 'season_sin constructive' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 58, note: 'USD/CNH neutral' },
      { label: 'China Demand', shortLabel: 'China', score: 70, note: 'Grid orders resilient' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 74, note: 'SI / HG breadth firm' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 86, note: 'Scarcity carry + COT' },
    ],
    auditNote: '12/12 positive weekly offsets · 2Y R² +0.152',
  },
  '120D': {
    key: '120D',
    label: '120D · 6 Months',
    window: '26-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.35, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.35, note: 'Fold-causal MRMR tree leg' },
      { model: 'RidgeCV / Theta', weight: 0.30, note: 'RidgeCV 30% cycle anchor' },
    ],
    spreadRole: 'Cash–3M Spread: +1 (structural cycle)',
    compositeScore: 76,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 71, note: '6M cycle expanding' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 82, note: 'OECD SDMX CLI 2026-11' },
      { label: 'China Demand', shortLabel: 'China', score: 74, note: 'SMH / EWY cycle lead' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 77, note: 'NFCI & HYG calm' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 75, note: 'Exchange draws steady' },
    ],
    auditNote: 'Replaced discontinued FRED (2024-01) · Gate 100.0',
  },
};

export interface CuprumStateFixture {
  key: CuprumMoodKey;
  label: string;
  assetStem: string;
  toneLabel: string;
  toneTone: 'positive' | 'neutral' | 'negative';
  headline: string;
  source: string;
  horizon: string;
  eventType: string;
  impactScoreLlm: string;
  finalScore: string;
  confidence: string;
  finbert: { pos: number; neu: number; neg: number };
  rationale: string;
  cuprumLine: string;
}

export const CUPRUM_STATES: Record<CuprumMoodKey, CuprumStateFixture> = {
  bull: {
    key: 'bull',
    label: 'Molten Bull',
    assetStem: 'cuprum-molten-bull',
    toneLabel: 'BULLISH',
    toneTone: 'positive',
    headline: 'Concentrate tightness narrows spot smelter treatment charges',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'supply_disruption',
    impactScoreLlm: '+0.46',
    finalScore: '+0.41',
    confidence: '0.68',
    finbert: { pos: 0.68, neu: 0.22, neg: 0.10 },
    rationale: 'Lower treatment charges signal tighter refined feedstock over the next several sessions, reinforcing constructive positioning without entering neural weights.',
    cuprumLine: 'Physical supply friction aligns with constructive multi-horizon structure. Watch LME draws to verify follow-through.',
  },
  neutral: {
    key: 'neutral',
    label: 'Tempered Neutral',
    assetStem: 'cuprum-tempered-neutral',
    toneLabel: 'BALANCED',
    toneTone: 'neutral',
    headline: 'Mixed China grid orders offset firmer dollar funding conditions',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'macro_crosswind',
    impactScoreLlm: '+0.04',
    finalScore: '+0.02',
    confidence: '0.54',
    finbert: { pos: 0.31, neu: 0.44, neg: 0.25 },
    rationale: 'Offsetting demand and FX wires point to range-bound price discovery; risk bands remain centered near baseline volatility.',
    cuprumLine: 'Signals are tempered and cross-currents balance each other. Let the 5D asymmetric cone frame risk rather than chasing noise.',
  },
  bear: {
    key: 'bear',
    label: 'Patina Bear',
    assetStem: 'cuprum-patina-bear',
    toneLabel: 'DEFENSIVE',
    toneTone: 'negative',
    headline: 'Exchange warehouse inflows coincide with firmer real yields',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'inventory_build',
    impactScoreLlm: '−0.48',
    finalScore: '−0.43',
    confidence: '0.71',
    finbert: { pos: 0.09, neu: 0.24, neg: 0.67 },
    rationale: 'Rising visible stocks alongside USD headwinds raise near-term downside tail risk; monitor invalidation barriers closely.',
    cuprumLine: 'Downside pressure dominates the wire right now. Defensive CQR lower bounds matter more than median upside hopes.',
  },
};

export const CUPRUM_MOOD_ORDER: readonly CuprumMoodKey[] = ['bull', 'neutral', 'bear'];

export interface EcosystemAsset {
  symbol: string;
  name: string;
  role: string;
  change: string;
  tone: 'up' | 'down';
  corrHint: string;
  roleDetail: string;
}

export const ECOSYSTEM_ASSETS: readonly EcosystemAsset[] = [
  { symbol: 'HG=F', name: 'COMEX Copper', role: 'Primary target', change: '+1.24%', tone: 'up', corrHint: 'Anchor', roleDetail: 'Weekday-deduplicated futures returns; core forecast target across 5D–120D.' },
  { symbol: 'FCX', name: 'Freeport-McMoRan', role: 'Miner beta', change: '+1.80%', tone: 'up', corrHint: 'High +', roleDetail: 'High-beta Americas copper producer tracking spot curve and operating leverage.' },
  { symbol: 'SCCO', name: 'Southern Copper', role: 'Low-cost miner', change: '+0.45%', tone: 'up', corrHint: 'High +', roleDetail: 'Long-reserve pure-play producer reflecting medium-horizon margin expectations.' },
  { symbol: 'BHP', name: 'BHP Group', role: 'Diversified', change: '−0.62%', tone: 'down', corrHint: 'Mod +', roleDetail: 'Global diversified miner adding China bulk-commodity sentiment context.' },
  { symbol: 'RIO', name: 'Rio Tinto', role: 'Diversified', change: '+0.91%', tone: 'up', corrHint: 'Mod +', roleDetail: 'Pairs iron-ore & copper exposure across Asian manufacturing cycles.' },
  { symbol: 'DXY', name: 'US Dollar Index', role: 'Macro FX', change: '−0.34%', tone: 'down', corrHint: 'Inv −', roleDetail: 'Inverse monetary headwind feeding HAR-YZ-Rough stress and macro residuals.' },
  { symbol: 'CL=F', name: 'WTI Crude', role: 'Energy cost', change: '+0.52%', tone: 'up', corrHint: 'Aux', roleDetail: 'Non-TFT auxiliary input capturing mining energy & industrial inflation shocks.' },
];

export const VSN_CORE_FOCUS: readonly { feature: string; share: number; group: string }[] = [
  { feature: 'HG=F_ret5', share: 26, group: 'Momentum' },
  { feature: 'close_sma_20_ratio', share: 22, group: 'Trend' },
  { feature: 'macro_fair_value_zscore', share: 20, group: 'Macro Ridge' },
  { feature: 'theta_5d_prior', share: 18, group: 'Prior' },
  { feature: 'signed_vol_ratio', share: 14, group: 'Vol-Adj' },
];

export const PIPELINE_STAGES: readonly { step: string; title: string; detail: string }[] = [
  { step: '01', title: 'GHA Cron', detail: 'Scheduled ingestion & weekday dedup' },
  { step: '02', title: 'Arq Worker', detail: 'Features, LLM scoring & inference' },
  { step: '03', title: 'Quality Gate + HF Hub', detail: 'Zero-leakage replay & revision pin' },
  { step: '04', title: 'Supabase Snapshot', detail: 'Atomic immutable serving rows' },
  { step: '05', title: 'FastAPI', detail: 'Read-only snapshot-only HTTP API' },
];

export const FAIL_OPEN_TIERS: readonly { track: string; chain: readonly string[]; note: string }[] = [
  {
    track: 'Foundation Prior',
    chain: ['Chronos-2 (w=0.25)', 'TFT-ASRO 100%'],
    note: 'Fails open if unavailable or val checks degrade',
  },
  {
    track: 'Commentary & Catalysts',
    chain: ['IFM K2-Horizon-375B', 'OpenRouter', 'FinBERT / Rules'],
    note: 'Zero pipeline stalls during upstream LLM outages',
  },
  {
    track: 'XAI & Calibration',
    chain: ['Asymmetric CQR', 'Realized Vol 20D'],
    note: 'Optional /api/explain/{symbol} never blocks serving',
  },
];

export interface EvidenceCard {
  horizon: HorizonKey;
  title: string;
  headlineMetric: string;
  headlineLabel: string;
  stats: readonly { label: string; value: string }[];
  verdict: string;
}

export const EMPIRICAL_EVIDENCE: readonly EvidenceCard[] = [
  {
    horizon: '5D',
    title: 'TFT-ASRO + Chronos-2 + Tactical v8',
    headlineMetric: '54.2%',
    headlineLabel: 'DA (57.7% Tactical act)',
    stats: [
      { label: '5-Off Net SR', value: '+0.629' },
      { label: 'Profit Factor', value: '1.54' },
      { label: 'TinyFalseHit', value: '1.3%' },
      { label: 'Model Conf.', value: '90% MCS' },
    ],
    verdict: '1.33 GB CPU RAM · 0.13 min GHA validation',
  },
  {
    horizon: '20D',
    title: 'Structural v5 (COMEX–LME Arb)',
    headlineMetric: '58.6%',
    headlineLabel: 'Directional Accuracy',
    stats: [
      { label: 'NOSh Sharpe', value: '+0.907' },
      { label: 'Slices Won', value: '17/25 (68%)' },
      { label: 'Quality Gate', value: '85.6' },
      { label: 'Warnings', value: '0 warns' },
    ],
    verdict: 'NetSh8 +1.13 · PF8 2.38 · MDD8 −12.1%',
  },
  {
    horizon: '60D',
    title: 'Structural v5 (season_sin, γ=0)',
    headlineMetric: '58.5%',
    headlineLabel: 'Directional Accuracy',
    stats: [
      { label: 'NOSh Sharpe', value: '+0.495' },
      { label: 'Weekly Offsets', value: '12/12 +' },
      { label: '2Y R²', value: '+0.152' },
      { label: 'Profit Factor', value: '1.74' },
    ],
    verdict: 'Live gate 78.3 · 1Y DA 67.3% (R² +0.186)',
  },
  {
    horizon: '120D',
    title: 'Structural v5 (Live OECD SDMX)',
    headlineMetric: '59.8%',
    headlineLabel: 'Directional Accuracy',
    stats: [
      { label: 'NOSh Sharpe', value: '+0.493' },
      { label: 'Profit Factor', value: '3.18' },
      { label: 'Quality Gate', value: '100.0' },
      { label: 'OECD CLI', value: '2026-11' },
    ],
    verdict: 'Replaced frozen FRED series (2024-01)',
  },
];

export const CHRONOS3_AUDIT = {
  rejected: 'Chronos-3 (156M–1.5B)',
  status: 'NO-GO',
  stats: [
    { label: 'CSCV PBO (S=16)', value: '0.74' },
    { label: 'Max DSR', value: '≤ 0.18' },
    { label: 'CPU RAM (VmHWM)', value: '3.63–7.82 GB' },
    { label: 'Leakage Trap', value: 'max_diff 1.3754' },
  ],
  summary:
    'Rejected after a 17.5-year, 98-variant audit. Default cross_learning=True leaked future batch windows, covariates eroded TFT orthogonality, and CPU footprint risked OOM compared with 120M Chronos-2 (1.33 GB, 90% MCS).',
} as const;
