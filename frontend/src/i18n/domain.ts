import { hasTranslationKey, translate, type Locale, type TranslationKey } from './translations';

type Translator = (key: TranslationKey, params?: Record<string, string | number>) => string;

export function localizeStance(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `stance.${value.trim().toUpperCase().replace(/\s+/g, '_')}`;
  return hasTranslationKey(key) ? t(key) : value.replace(/_/g, ' ');
}

export function localizeSentimentLabel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return t('sentiment.neutral');
  const norm = value.trim().toLowerCase();
  if (norm === 'bullish') return t('sentiment.bullish');
  if (norm === 'bearish') return t('sentiment.bearish');
  if (norm === 'neutral') return t('sentiment.neutral');
  return value;
}

export function localizeValuationRegime(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return t('valuation.FAIR_VALUE');
  const key = `valuation.${value.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : value.replace(/_/g, ' ');
}

export function localizeRiskLevel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `risk.${value.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : value;
}

export function localizeConvictionLabel(
  value: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!value) return '—';
  const key = `conviction.${value.trim().toUpperCase().replace(/\s+/g, '_')}`;
  return hasTranslationKey(key) ? t(key) : value;
}

export function localizeDriverCategory(
  category: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!category) return '';
  const key = `driverCat.${category}`;
  return hasTranslationKey(key) ? t(key) : category;
}

export function localizePillarLabel(
  pillarKey: string | null | undefined,
  fallback: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
  short = false,
): string {
  if (pillarKey) {
    const key = short ? `pillar.${pillarKey}.short` : `pillar.${pillarKey}`;
    if (hasTranslationKey(key)) return t(key);
  }
  return fallback || (pillarKey ? pillarKey.replace(/_/g, ' ') : '—');
}

export function localizeEventType(
  raw: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!raw) return '—';
  const norm = raw.trim().toLowerCase();
  const key = `event.${norm}`;
  if (hasTranslationKey(key)) return t(key);
  return norm
    .split('_')
    .map((word) => (word.length ? word[0].toLocaleUpperCase(locale === 'tr' ? 'tr-TR' : 'en-US') + word.slice(1) : ''))
    .join(' ');
}

export function localizeHeadlineRegime(
  raw: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!raw) return '';
  const key = `catalyst.regime.${raw.trim().toUpperCase()}`;
  return hasTranslationKey(key) ? t(key) : raw.replace(/_/g, ' ');
}

export function localizeHeatmapGroup(
  name: string,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (locale === 'en') return name;
  const key = `hmGroup.${name}`;
  return hasTranslationKey(key) ? t(key) : name;
}

export function localizeSystemStatus(
  status: string | null | undefined,
  locale: Locale,
  t: Translator = (k, p) => translate(locale, k, p),
): string {
  if (!status) return '—';
  const norm = status.trim().toLowerCase();
  const key = `system.status.${norm}`;
  return hasTranslationKey(key) ? t(key) : status;
}

export function localizeHorizonLabel(
  raw: string | null | undefined,
  locale: Locale,
): string {
  if (!raw) return '';
  if (locale === 'en') return raw;
  const norm = raw.trim().toLowerCase();
  if (norm === '5-day cumulative log return (primary)') return '5 günlük birikimli log getiri (birincil)';
  if (norm === '5d' || norm === '5-day') return '5G';
  if (norm === '1 month (20d)') return '1 Ay (20G)';
  if (norm === '1 quarter (60d)') return '1 Çeyrek (60G)';
  if (norm === '6 months (120d)') return '6 Ay (120G)';
  return raw;
}

export function localizeRecentBasis(basis: string | null | undefined, locale: Locale, t: Translator): string {
  const raw = basis?.trim();
  if (!raw) return t('focus.basis5');
  if (locale === 'en') return raw;
  const match = raw.match(/^(\d+)\s+sessions?$/i);
  if (match) return t('focus.basisN', { n: match[1] });
  return raw;
}

const KNOWN_EXPLAIN_NOTES_RE = /Model focus only: variable-selection \(VSN\) weights/i;

export function localizeExplainNotes(
  notes: string | null | undefined,
  locale: Locale,
  t: Translator,
): string {
  if (!notes) return '';
  if (locale === 'tr' && KNOWN_EXPLAIN_NOTES_RE.test(notes)) {
    return t('focus.notesDefault');
  }
  return notes;
}

export function localizeLongTermMessage(
  msg: string | null | undefined,
  locale: Locale,
  t: Translator,
): string {
  if (!msg) return t('lt.emptyDesc');
  if (locale === 'tr') {
    if (/No long-term outlook snapshot available yet/i.test(msg)) return t('lt.unavailableDefault');
    if (/temporarily unavailable/i.test(msg)) return t('lt.unavailableTemp');
  }
  return msg;
}

export function localizeExhaustionMessage(
  msg: string | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!msg) return null;
  if (locale === 'tr' && /Supply-disruption headlines are crowded/i.test(msg)) {
    return t('catalyst.msg.exhaustion');
  }
  return msg;
}

export function localizeConeWarningMessage(
  msg: string | null | undefined,
  dominant: { event_type?: string | null; label?: string | null; distinct_sources?: number | null } | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!msg) return null;
  if (locale === 'en') return msg;

  if (/Supply-disruption headlines are crowded/i.test(msg)) {
    return t('catalyst.msg.exhaustion');
  }
  if (/Unusual cross-publisher burst/i.test(msg)) {
    return t('catalyst.msg.narrativeShift');
  }
  const hasWhipsaw = /crowded-headline exhaustion|two-way whipsaw/i.test(msg);
  const corrobMatch = msg.match(/Active\s+(.+?)\s+catalyst corroborated across\s+(\d+)\s+sources/i);
  if (corrobMatch) {
    const label = dominant?.event_type
      ? localizeEventType(dominant.event_type, locale, t).toLocaleLowerCase('tr-TR')
      : corrobMatch[1];
    const sources = dominant?.distinct_sources ?? corrobMatch[2];
    const base = t('catalyst.msg.corroborated', { label, sources });
    return hasWhipsaw ? `${base} ${t('catalyst.msg.whipsawSuffix')}` : base;
  }
  return msg;
}

export function localizeVerdict(verdict: string | null | undefined, locale: Locale): string {
  if (!verdict) return '—';
  if (locale === 'en') return verdict;
  const upper = verdict.trim().toUpperCase();
  if (upper === 'PASS' || upper === 'PASSED') return 'GEÇTİ';
  if (upper === 'FAIL' || upper === 'FAILED') return 'BAŞARISIZ';
  if (upper === 'KEEP_CHAMPION') return 'ŞAMPİYON KORUNDU';
  if (upper === 'PROMOTE_CHALLENGER' || upper === 'PROMOTE') return 'ADAY YÜKSELTİLDİ';
  if (upper === 'REJECT' || upper === 'REJECTED') return 'REDDEDİLDİ';
  if (upper === 'STRONG' || upper === 'STRONG_PASS') return 'GÜÇLÜ GEÇTİ';
  if (upper === 'WARN' || upper === 'WARNING') return 'UYARI';
  if (upper === 'INCONCLUSIVE') return 'SONUÇSUZ';
  return verdict;
}

export function localizeGateNote(note: string, locale: Locale): string {
  if (locale === 'en') return note;
  const missingMatch = note.match(/^Missing(?:\/invalid)?\s+([a-z0-9_]+)$/i);
  if (missingMatch) return `Eksik / geçersiz metrik: ${missingMatch[1]}`;
  const outsideMatch = note.match(/^WeeklyPI80=([0-9.-]+)\s+outside\s+\[([0-9.-]+),\s*([0-9.-]+)\]$/i);
  if (outsideMatch) {
    return `Haftalık PI80 (${outsideMatch[1]}), [${outsideMatch[2]}, ${outsideMatch[3]}] aralığının dışında`;
  }
  const collapseMatch = note.match(/^WeeklyMagnitudeCollapse=([0-9.-]+)\s*<\s*([0-9.-]+)$/i);
  if (collapseMatch) return `Haftalık büyüklük çökmesi: ${collapseMatch[1]} < ${collapseMatch[2]}`;
  const signCollapse = note.match(/^WeeklySignCollapse=/i);
  if (signCollapse) return `Haftalık işaret çökmesi: ${note.replace(/^WeeklySignCollapse=/i, '')}`;
  const cmpMatch = note.match(/^(Weekly[A-Za-z0-9]+)=([0-9.-]+)\s*([<>])\s*([0-9.-]+)$/);
  if (cmpMatch) {
    return `${cmpMatch[1]}: ${cmpMatch[2]} ${cmpMatch[3]} ${cmpMatch[4]} eşiğini ihlal etti`;
  }
  return note;
}

export function localizeGaugeStatus(
  status: 'PASS' | 'WARN' | 'FAIL' | 'DIAG' | 'N/A',
  locale: Locale,
): string {
  if (locale === 'en') return status;
  if (status === 'PASS') return 'GEÇTİ';
  if (status === 'WARN') return 'UYARI';
  if (status === 'FAIL') return 'KALDI';
  if (status === 'DIAG') return 'TEŞHİS';
  return 'YOK';
}

export interface CatalystRadarLike {
  status?: string | null;
  cone_override_warning?: boolean | null;
  cone_warning_message?: string | null;
  exhaustion_warning?: boolean | null;
  exhaustion_message?: string | null;
  headline_regime?: string | null;
  dominant_cluster?: {
    event_type?: string | null;
    label?: string | null;
    distinct_sources?: number | null;
    corroborated?: boolean | null;
  } | null;
}

/**
 * Build localized Catalyst Radar warning text directly from structured fields
 * (status, regime, dominant_cluster, corroborated, distinct_sources) rather
 * than relying on English sentence regexes.
 */
export function formatCatalystWarning(
  radar: CatalystRadarLike | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!radar) return null;
  if (locale === 'en') return radar.cone_warning_message ?? null;

  const dom = radar.dominant_cluster;
  const isCorroborated = Boolean(dom?.corroborated);
  if (isCorroborated && dom) {
    const label = dom.event_type
      ? localizeEventType(dom.event_type, locale, t).toLocaleLowerCase('tr-TR')
      : (dom.label ?? t('catalyst.regime.CORROBORATED_CATALYST').toLocaleLowerCase('tr-TR'));
    const sources = dom.distinct_sources ?? 0;
    const base = t('catalyst.msg.corroborated', { label, sources });
    return radar.exhaustion_warning ? `${base} ${t('catalyst.msg.whipsawSuffix')}` : base;
  }
  if (radar.exhaustion_warning) {
    return t('catalyst.msg.exhaustion');
  }
  if (radar.headline_regime === 'NARRATIVE_SHIFT' && radar.cone_override_warning) {
    return t('catalyst.msg.narrativeShift');
  }
  return localizeConeWarningMessage(radar.cone_warning_message, dom, locale, t);
}

/** Structured Catalyst Radar exhaustion warning without English regex matching. */
export function formatCatalystExhaustion(
  radar: CatalystRadarLike | null | undefined,
  locale: Locale,
  t: Translator,
): string | null {
  if (!radar?.exhaustion_warning) return null;
  if (locale === 'tr') return t('catalyst.msg.exhaustion');
  return radar.exhaustion_message ?? null;
}

const FEATURE_SYMBOLS_TR: ReadonlyArray<readonly [string, string]> = [
  ['DX_Y_NYB', 'ABD Dolar Endeksi'],
  ['DX-Y.NYB', 'ABD Dolar Endeksi'],
  ['HG_F', 'Bakır Vadeli'],
  ['HG=F', 'Bakır Vadeli'],
  ['CL_F', 'Ham Petrol'],
  ['CL=F', 'Ham Petrol'],
  ['GC_F', 'Altın'],
  ['GC=F', 'Altın'],
  ['SI_F', 'Gümüş'],
  ['SI=F', 'Gümüş'],
  ['ALI_F', 'Alüminyum Vadeli'],
  ['ALI=F', 'Alüminyum Vadeli'],
  ['HBM_TO', 'Hudbay Minerals'],
  ['HBM.TO', 'Hudbay Minerals'],
  ['LUN_TO', 'Lundin Mining'],
  ['LUN.TO', 'Lundin Mining'],
  ['GXC', 'Çin Büyük Ölçek'],
  ['FXI', 'Çin Büyük Ölçek ETF'],
  ['EEM', 'Gelişen Piyasalar ETF'],
  ['FXA', 'Avustralya Doları ETF'],
  ['CEW', 'GP Para Birimleri ETF'],
  ['CPER', 'ABD Bakır Endeks Fonu'],
  ['UUP', 'ABD Dolar Boğa ETF'],
  ['USO', 'ABD Petrol Fonu'],
  ['TIP', 'TIPS Tahvil ETF'],
  ['DBA', 'Tarım Emtia ETF'],
  ['DBB', 'Baz Metaller ETF'],
  ['DBC', 'Geniş Emtia ETF'],
  ['^TNX', 'ABD 10Y Faizi'],
  ['^VIX', 'VIX Oynaklık'],
  ['^GSPC', 'S&P 500'],
];

const FEATURE_INDICATORS_TR: Record<string, string> = {
  ret1: '1 günlük fiyat değişimi',
  ret2: '2 günlük fiyat değişimi',
  ret5: '5 günlük fiyat değişimi',
  ret10: '10 günlük fiyat değişimi',
  ret20: '20 günlük fiyat değişimi',
  RSI_14: '14 günlük fiyat ivmesi (RSI)',
  ema_fast_slow_spread: '5g vs 20g ÜHO makası',
  vol_5_20_ratio: '5g / 20g oynaklık oranı',
  risk_adj_ret5: '5 günlük riske göre düzeltilmiş getiri',
  risk_adj_ret10: '10 günlük riske göre düzeltilmiş getiri',
  risk_adj_ret20: '20 günlük riske göre düzeltilmiş getiri',
  signed_vol_ratio: 'Yönlü oynaklık değişimi',
  theta_5d_prior: '5 günlük istatistiksel trend öncülü',
  macro_fair_value_zscore: 'Makro adil değer sapması',
  miner_copper_lead_5d: 'Bakır madencileri vs vadeli (5G öncül)',
  macro_equity_lead_1d: 'Küresel makro ve hisse öncülü (1G)',
  clv_1d: 'Günlük kapanış konumu (alım baskısı)',
  fx_copper_val_20d: 'Emtia para birimleri vs bakır (20G)',
  emfx_stretch_10d: 'GP para birimleri vs bakır sapması (10G)',
  metal_pl_spread_10d: 'Platin vs bakır makası (10G)',
  day_of_week: 'Haftanın işlem günü',
  price_sma_ratio: 'Fiyat / 20 günlük ortalama',
  target: 'Model hedefi (ertesi gün değişimi)',
};

const FEATURE_DESCRIPTIONS_TR: Record<string, string> = {
  miner_copper_lead_5d: 'Hisse kaynaklı ivmeyi yakalamak için büyük bakır madencilerinin (FCX, SCCO, COPX) 5 günlük hareketini vadeli bakırla karşılaştırır.',
  macro_equity_lead_1d: 'Bakır madencileri, Çin/GP para birimleri ve ters ABD Doları gücünden gelen 1 günlük bileşik itiş.',
  clv_1d: 'Bakırın günlük en yüksek–en düşük aralığındaki kapanış konumu (+1 zirveye yakın alım, −1 dibe yakın satış baskısı).',
  signed_vol_ratio: 'Kısa vadeli oynaklığın yukarı mı yoksa aşağı yönlü fiyat hareketinde mi genişlediğini ölçer.',
  fx_copper_val_20d: 'Emtia para birimleri (AUD, GP döviz) ile bakır vadeli arasındaki 20 günlük görece değerleme farkı.',
  emfx_stretch_10d: 'Gelişen piyasa para birimleri ile bakır arasındaki 10 günlük oynaklık düzeltmeli ayrışma.',
  metal_pl_spread_10d: 'Endüstriyel metal rotasyonunu yakalayan platin–bakır 10 günlük görece hareketi.',
  day_of_week: 'Pazartesi–Cuma seansları arasındaki hafta içi mevsimsellik (takas ve hafta sonu öncesi pozisyonlanma).',
  theta_5d_prior: 'Bakırın son fiyat yörüngesinden türetilen 5 günlük temel trend projeksiyonu.',
  macro_fair_value_zscore: 'Bakırın makro sepetin (USD, petrol, Çin, madenciler) ima ettiği düzeyin ne kadar üzerinde veya altında işlem gördüğü.',
  close_sma_20_ratio: 'Bakırın son kapanışı ile 20 günlük hareketli ortalaması arasındaki mesafe (ortalamaya dönüş vs trend).',
  ret5: 'Kısa vadeli ivmeyi yakalayan 5 günlük birikimli bakır getirisi.',
  RSI_14: 'Aşırı alım/aşırı satım ivmesini izleyen 14 günlük göreceli güç endeksi.',
};

function splitFeatureSymbolToken(feature: string): { symbolTr: string | null; token: string } {
  const f = feature.trim();
  for (const [prefix, trName] of FEATURE_SYMBOLS_TR) {
    if (f.startsWith(`${prefix}_`)) {
      return { symbolTr: trName, token: f.slice(prefix.length + 1) };
    }
  }
  if (/^(?:ret|lag_ret|sma|ema|rsi|vol|price_sma|close_sma|to_sma|target)/i.test(f)) {
    return { symbolTr: 'Bakır Vadeli', token: f };
  }
  const idx = f.indexOf('_');
  if (idx > 0) {
    const maybeSym = f.slice(0, idx);
    if (/^[A-Z0-9^=.-]{1,12}$/.test(maybeSym)) {
      return { symbolTr: maybeSym, token: f.slice(idx + 1) };
    }
  }
  return { symbolTr: null, token: f };
}

function translateIndicatorTokenTr(token: string): string | null {
  if (token in FEATURE_INDICATORS_TR) return FEATURE_INDICATORS_TR[token];
  const lower = token.toLowerCase();
  if (lower in FEATURE_INDICATORS_TR) return FEATURE_INDICATORS_TR[lower];
  const mSma = lower.match(/^(?:to_)?sma_(\d+)$/);
  if (mSma) return `${mSma[1]} günlük hareketli ortalama`;
  const mEma = lower.match(/^ema_(\d+)$/);
  if (mEma) return `${mEma[1]} günlük ağırlıklı ortalama`;
  const mVol = lower.match(/^vol_(\d+)$/);
  if (mVol) return `${mVol[1]} günlük fiyat oynaklığı`;
  const mCsma = lower.match(/^close_sma_(\d+)_ratio$/);
  if (mCsma) return `Fiyat / ${mCsma[1]} günlük ortalama`;
  const mRsi = lower.match(/^rsi_(\d+)$/);
  if (mRsi) return `${mRsi[1]} günlük fiyat ivmesi (RSI)`;
  const mLag = lower.match(/^lag_ret(?:1|2)?_(\d+)$/);
  if (mLag) return `${mLag[1]} günlük gecikmeli getiri`;
  const mRet = lower.match(/^ret(\d+)$/);
  if (mRet) return `${mRet[1]} günlük fiyat değişimi`;
  if (lower.startsWith('emb_') || lower.startsWith('news_emb_')) {
    return `haber gömme bileşeni ${token.split('_').pop()}`;
  }
  if (lower.startsWith('sentiment')) {
    return lower.includes('news_count') ? 'günlük haber hacmi' : 'duyarlılık endeksi';
  }
  return null;
}

const SELF_DESCRIBING_TOKENS = new Set([
  'miner_copper_lead_5d',
  'macro_equity_lead_1d',
  'fx_copper_val_20d',
  'emfx_stretch_10d',
  'metal_pl_spread_10d',
]);

/** Deterministic zero-LLM localization for XAI feature labels from `features.py`. */
export function localizeFeatureLabel(
  feature: string | null | undefined,
  fallbackLabel: string | null | undefined,
  locale: Locale,
): string {
  const fallback = fallbackLabel || feature || '—';
  if (locale === 'en' || !feature) return fallback;
  const { symbolTr, token } = splitFeatureSymbolToken(feature);
  const indTr = translateIndicatorTokenTr(token);
  if (!indTr) return fallback;
  if (symbolTr && !SELF_DESCRIBING_TOKENS.has(token.toLowerCase())) {
    return `${symbolTr} · ${indTr}`;
  }
  return indTr[0].toLocaleUpperCase('tr-TR') + indTr.slice(1);
}

/** Deterministic zero-LLM localization for 5-pillar macro scorecard metric names. */
const PILLAR_METRIC_LABELS_TR: Record<string, string> = {
  'Price vs 40W Trend': 'Fiyat / 40H Trend',
  'Price vs 10W Trend': 'Fiyat / 10H Trend',
  '52W Drawdown': '52H Zirveden Düşüş',
  '26W Annualized Vol': '26H Yıllıklandırılmış Oynaklık',
  'US Dollar 26W Trend': 'ABD Doları 26H Trend',
  '10Y Real Yield 12W Chg': '10Y Reel Faiz 12H Değişim',
  '10Y US Real Yield': 'ABD 10Y Reel Faiz',
  'US High-Yield Credit (HYG) 12W': 'ABD Yüksek Getirili Kredi (HYG) 12H',
  'Financial Conditions (NFCI 26W)': 'Finansal Koşullar (NFCI 26H)',
  'AUD Commodity FX 26W': 'AUD Emtia Döviz 26H',
  'China Equities (GXC) 12W': 'Çin Hisseleri (GXC) 12H',
  'USD/CNH 12W Move': 'USD/CNH 12H Hareket',
  'AI / Semis CapEx vs HG (12W)': 'AI / Yarı İletken CapEx vs HG (12H)',
  'Korea Exports (EWY) vs HG (12W)': 'Kore İhracatı (EWY) vs HG (12H)',
  'OECD China CLI 12W Chg': 'OECD Çin Öncü Göstergesi (12H)',
  'Major Miners vs HG=F (12W)': 'Büyük Madenciler vs HG=F (12H)',
  'COPX vs HG=F (12W)': 'COPX vs HG=F (12H)',
  'Metals & Mining vs HG=F (12W)': 'Metal & Madencilik vs HG=F (12H)',
  'Copper / Gold Ratio 12W': 'Bakır / Altın Oranı 12H',
  'LME Stock 12W Chg': 'LME Stok 12H Değişim',
  'LME Stock 3Y Percentile': 'LME Stok 3Y Yüzdelik',
  'LME Stock 52W Z': 'LME Stok 52H Z',
  'LME Cash–3M Spread': 'LME Spot–3A Makası',
  'COMEX–LME Arb (4W Chg)': 'COMEX–LME Arbitraj (4H Değişim)',
  'CFTC Funds Net (% OI)': 'CFTC Fonlar Net (% OI)',
  'Spec vs Producer Divergence': 'Spekülatör vs Üretici Ayrışması',
};

export function localizeScorecardMetricName(name: string, locale: Locale): string {
  if (locale === 'en') return name;
  return PILLAR_METRIC_LABELS_TR[name] ?? name;
}

/** Deterministic zero-LLM localization for XAI feature descriptions from `features.py`. */
export function localizeFeatureDescription(
  feature: string | null | undefined,
  fallbackDescription: string | null | undefined,
  locale: Locale,
): string {
  const fallback = fallbackDescription || '';
  if (locale === 'en' || !feature) return fallback;
  const { symbolTr, token } = splitFeatureSymbolToken(feature);
  const rich = FEATURE_DESCRIPTIONS_TR[token] || FEATURE_DESCRIPTIONS_TR[token.toLowerCase()];
  if (rich) return rich;
  const indTr = translateIndicatorTokenTr(token);
  if (indTr && symbolTr) return `${symbolTr} — ${indTr}`;
  if (indTr) return indTr;
  return fallback;
}
