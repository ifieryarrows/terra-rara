import type { Locale } from '../../i18n/translations';

export interface ChangelogEntry {
  id: string;
  date: string;
  version: string;
  category: 'Model' | 'Calibration' | 'UI / UX' | 'Data';
  title: Record<Locale, string>;
  summary: Record<Locale, string>;
  bullets: Record<Locale, ReadonlyArray<{ text: string; code?: string }>>;
}

export const CHANGELOG_ENTRIES: ReadonlyArray<ChangelogEntry> = [
  {
    id: '2026-12-20-directional-corridor',
    date: '2026-12-20',
    version: 'v2.9',
    category: 'UI / UX',
    title: {
      en: '5D Directional Corridor, 4-Theme Obsidian & Starlit Changelog',
      tr: '5G Yönlü Koridor, 4 Tema Obsidiyen ve Yıldızlı Sürüm Notları',
    },
    summary: {
      en: 'Aligned 5D cone presentation with the long-term directional quantile slice, refined matte Obsidian theming with EN/TR localization, and added Cuprum memory anchors.',
      tr: '5G koni sunumu uzun vade yönlü kantil dilimiyle hizalandı; Obsidiyen tema ailesi, EN/TR dil desteği ve Cuprum bellek çıpaları devreye alındı.',
    },
    bullets: {
      en: [
        { text: 'Added LT-style directional corridor slicing gated by Tactical 5D v8 stance', code: 'directional_corridor' },
        { text: 'Launched Obsidian, Warm Forge, Midnight Slate, and Paper Light themes with FOUC-free meta sync', code: 'data-cm-theme' },
        { text: 'Replaced the command bar 5D bias readout with a scrolling metals ticker and Market Stress pill', code: 'MetalsTickerStrip' },
        { text: 'Upgraded encoder focus to a 100% proportional attribution ribbon with Ask Cuprum memory links', code: 'memory_notes' },
      ],
      tr: [
        { text: 'Tactical 5D v8 yön kapısıyla çalışan yönlü kantil dilimleme koridoru eklendi', code: 'directional_corridor' },
        { text: 'Obsidiyen, Sıcak Ocak, Gece Arduvazı ve Açık Kâğıt temaları FOUC korumalı olarak eklendi', code: 'data-cm-theme' },
        { text: 'Üst başlıktaki 5D Bias yerine kayan metal/emtia fiyat bandı ve Piyasa Stresi hapı getirildi', code: 'MetalsTickerStrip' },
        { text: 'Encoder odağı %100 oransal şeride ve Cuprum bellek açıklamalarına yükseltildi', code: 'memory_notes' },
      ],
    },
  },
  {
    id: '2026-12-19-volregime-v8',
    date: '2026-12-19',
    version: 'v2.8',
    category: 'Model',
    title: {
      en: 'Soft-Gated Vol-Regime Ridge & Tactical 5D v8',
      tr: 'Volatilite-Rejimli Ridge ve Tactical 5D v8',
    },
    summary: {
      en: 'Separated calm vs. high-volatility mean-reversion regimes inside the causal linear prior and upgraded excursion heads to concave volatility scaling.',
      tr: 'Nedensel doğrusal önsel içinde sakin ve yüksek volatilite rejimleri ayrıştırıldı; ekskürsiyon başlıkları konkav ölçeklemeye taşındı.',
    },
    bullets: {
      en: [
        { text: 'Introduced soft-gated volatility-regime Ridge prior with fail-open static fallback', code: 'vol_regime_temp_mult=0.45' },
        { text: 'Pruned dead theta feature from Head 1B and added train-only p98 winsorization', code: 'tactical_5d_v8' },
        { text: 'Fixed ensemble seed over-rejection using causal train-mean-centered polarity checks', code: 'val_centered_pos_rate' },
      ],
      tr: [
        { text: 'Statik fallback korumalı yumuşak kapılı volatilite-rejimli Ridge önseli eklendi', code: 'vol_regime_temp_mult=0.45' },
        { text: 'Head 1B içinden ölü theta özelliği çıkarıldı ve eğitim-bazlı p98 kırpma eklendi', code: 'tactical_5d_v8' },
        { text: 'Seed aşırı elemesi train-mean merkezli polarite kontrolüyle giderildi', code: 'val_centered_pos_rate' },
      ],
    },
  },
  {
    id: '2026-12-08-lt-v5-oecd',
    date: '2026-12-08',
    version: 'v2.7',
    category: 'Data',
    title: {
      en: 'Long-Term Committee v5 & Live OECD SDMX CLI',
      tr: 'Uzun Vade Komite v5 ve Canlı OECD SDMX CLI',
    },
    summary: {
      en: 'Replaced discontinued FRED CLI feeds with the official OECD SDMX API and shipped orthogonal 20D/60D/120D committee calibration.',
      tr: 'Güncellemesi duran FRED CLI serileri resmi OECD SDMX API ile değiştirildi; ortogonal 20G/60G/120G komite kalibrasyonu canlıya alındı.',
    },
    bullets: {
      en: [
        { text: 'Migrated US/CN leading indicators to live OECD SDMX with fail-open fallback', code: 'lt_committee_v5' },
        { text: 'Persisted deduplicated LME warehouse snapshots with delta-only upserts', code: 'lme_warehouse_data' },
        { text: 'Added horizon-inverted LME Cash–3M spread sign logic (-1 on 5D vs +1 on 60D–120D)', code: 'physical_feeds.py' },
      ],
      tr: [
        { text: 'ABD/Çin öncü göstergeleri canlı OECD SDMX beslemesine geçirildi', code: 'lt_committee_v5' },
        { text: 'LME depo verileri yalnızca değişen satırları güncelleyecek şekilde kalıcılaştı', code: 'lme_warehouse_data' },
        { text: 'Vade-ters LME Cash–3M spread işaret kuralı eklendi (5G -1, 60G–120G +1)', code: 'physical_feeds.py' },
      ],
    },
  },
  {
    id: '2026-11-27-ewma-har-cqr',
    date: '2026-11-27',
    version: 'v2.6',
    category: 'Calibration',
    title: {
      en: 'EWMA-0.94 + HAR-YZ-Rough Stress & Asymmetric Split CQR',
      tr: 'EWMA-0.94 + HAR-YZ-Rough Stres ve Asimetrik Split CQR',
    },
    summary: {
      en: 'Deployed pure-JSON causal forward volatility blending and two-sided asymmetric conformal quantile calibration across all four inference paths.',
      tr: 'Dört çıkarım yolunun tamamında saf JSON nedensel oynaklık ve iki yönlü asimetrik konformal kalibrasyon devreye alındı.',
    },
    bullets: {
      en: [
        { text: 'Blended RiskMetrics EWMA-0.94 with HAR-YZ-Rough Ridge variance for dual stress heads', code: 'ewma_har_yz_rough_v2_json' },
        { text: 'Enabled two-sided CQR scaling driven by Tactical 5D skew_tilt while keeping q50 invariant', code: 'asymmetric_cqr_vol_normalized' },
        { text: 'Enforced absolute vol-percentile guards so protracted crises never display CALM', code: 'vol5_p75 / vol5_p90' },
      ],
      tr: [
        { text: 'Çift stres başlığı için EWMA-0.94 ile HAR-YZ-Rough Ridge varyansı harmanlandı', code: 'ewma_har_yz_rough_v2_json' },
        { text: 'q50 sabit tutularak Tactical 5D skew_tilt güdümlü asimetrik CQR açıldı', code: 'asymmetric_cqr_vol_normalized' },
        { text: 'Uzayan krizlerde hatalı CALM etiketini önleyen mutlak yüzdelik koruması eklendi', code: 'vol5_p75 / vol5_p90' },
      ],
    },
  },
];
