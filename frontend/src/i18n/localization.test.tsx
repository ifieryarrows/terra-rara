// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { PreferencesProvider } from '../contexts/PreferencesContext';
import { AppShell } from '../layouts/AppShell';
import { CopperRadarCard } from '../features/dashboard/CopperRadarCard';
import { ModelReliability } from '../features/forecast/ModelReliability';
import { NewsDetailDrawer } from '../features/news/NewsDetailDrawer';
import { SystemPage } from '../pages/SystemPage';
import { LandingPage } from '../features/landing/LandingPage';
import { DeskCommandPalette } from '../features/dashboard/DeskCommandPalette';
import { Tactical5DTicket } from '../features/dashboard/Tactical5DTicket';
import { ResearchBriefPanel } from '../features/dashboard/ResearchBriefPanel';
import { CuprumCompanionPanel } from '../components/CuprumCompanionPanel';
import { ModelsSkeleton } from '../components/skeletons/ModelsSkeleton';
import { SystemSkeleton } from '../components/skeletons/SystemSkeleton';
import { ValidationSkeleton } from '../components/skeletons/ValidationSkeleton';
import { EN_MESSAGES } from './locales/en';
import { TR_MESSAGES } from './locales/tr';
import { loadLocale } from './translations';
import { loadCuprumLocale } from './cuprumRegistry';
import { createLocaleFormatters } from './format';
import {
  formatCatalystExhaustion,
  formatCatalystWarning,
  localizeConeWarningMessage,
  localizeDriverCategory,
  localizeEventType,
  localizeExhaustionMessage,
  localizeExplainNotes,
  localizeFeatureDescription,
  localizeFeatureLabel,
  localizeGateNote,
  localizeGaugeStatus,
  localizeHeatmapGroup,
  localizeHorizonLabel,
  localizeLongTermMessage,
  localizePillarLabel,
  localizeRecentBasis,
  localizeSentimentLabel,
  localizeStance,
  localizeSystemStatus,
  localizeVerdict,
} from './domain';
import { formatTileChange, formatTilePrice } from '../features/heatmap/heatmap-layout';
import { buildCuprumBriefing, cleanFeatureLabel, composeCuprumReply, signalPhrase } from '../utils/cuprumVoice';
import { buildCuprumContext, createCuprumRuntime, resolveCuprumNode } from '../utils/cuprumDialogue';
import type { CommentaryResponse } from '../types';

vi.mock('../hooks/useNews', () => ({
  useNewsDetail: () => ({ data: null }),
}));

vi.mock('../hooks/useQueries', async (orig) => {
  const actual = await orig<typeof import('../hooks/useQueries')>();
  return {
    ...actual,
    useSystemStatus: () => ({
      data: {
        status: 'healthy',
        last_pipeline_status: 'ok',
        models_found: 3,
        redis_ok: true,
        price_bar_staleness_days: 1,
        last_snapshot_age_seconds: 1200,
      },
      isLoading: false,
      isError: false,
      isFetching: false,
      refetch: vi.fn(),
    }),
  };
});

beforeAll(async () => {
  if (typeof window !== 'undefined' && typeof window.matchMedia !== 'function') {
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
  }
  await Promise.all([loadLocale('tr'), loadCuprumLocale('tr')]);
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  document.documentElement.lang = 'en';
});

const PLACEHOLDER_RE = /\{(\w+)\}/g;

function extractPlaceholders(value: string): string[] {
  return [...value.matchAll(PLACEHOLDER_RE)].map((m) => m[1]).sort();
}

describe('i18n catalog integrity', () => {
  it('maintains 1:1 key parity, matching placeholders, and non-empty strings between EN and TR', () => {
    const enKeys = Object.keys(EN_MESSAGES).sort();
    const trKeys = Object.keys(TR_MESSAGES).sort();
    expect(trKeys).toEqual(enKeys);

    const mismatches: string[] = [];
    for (const key of enKeys as Array<keyof typeof EN_MESSAGES>) {
      const enVal = EN_MESSAGES[key];
      const trVal = TR_MESSAGES[key];
      if (!enVal.trim()) mismatches.push(`Empty EN value: ${key}`);
      if (!trVal.trim()) mismatches.push(`Empty TR value: ${key}`);
      const enVars = extractPlaceholders(enVal);
      const trVars = extractPlaceholders(trVal);
      if (enVars.join(',') !== trVars.join(',')) {
        mismatches.push(`Placeholder mismatch for ${key}: EN=[${enVars}] vs TR=[${trVars}]`);
      }
    }
    expect(mismatches).toEqual([]);
  });
});

describe('Intl locale formatting', () => {
  it('formats numbers, percents, prices, durations, relative times, plurals, and Turkish casing accurately', () => {
    const en = createLocaleFormatters('en');
    const tr = createLocaleFormatters('tr');

    expect(en.num(1234.56, 2)).toBe('1,234.56');
    expect(tr.num(1234.56, 2)).toBe('1.234,56');
    expect(en.num(2.345, 2, { signed: true })).toBe('+2.35');
    expect(tr.num(2.345, 2, { signed: true })).toBe('+2,35');

    expect(en.pct(0.125, 1)).toBe('12.5%');
    expect(tr.pct(0.125, 1)).toBe('%12,5');
    expect(en.pct(-2.5, 2, { signed: true, isRatio: false })).toBe('-2.50%');
    expect(tr.pct(-2.5, 2, { signed: true, isRatio: false })).toBe('-%2,50');
    expect(formatTileChange(2, 'en')).toBe('+2.00%');
    expect(formatTileChange(2, 'tr')).toBe('+%2,00');
    expect(formatTilePrice(1234.5, 'en')).toBe('$1,234.50');
    expect(formatTilePrice(1234.5, 'tr')).toBe('$1.234,50');

    expect(en.duration(3661)).toBe('1h 1m');
    expect(tr.duration(3661)).toBe('1sa 1dk');
    expect(tr.duration(65)).toBe('1dk 5sn');

    const now = Date.UTC(2026, 11, 20, 12, 0, 0);
    expect(en.relativeTime(new Date(now).toISOString(), now)).toBe('just now');
    expect(tr.relativeTime(new Date(now).toISOString(), now)).toBe('şimdi');
    expect(tr.relativeTime(new Date(now - 5 * 60_000).toISOString(), now)).toMatch(/5 dk/);

    expect(tr.upper('istanbul')).toBe('İSTANBUL');
    expect(tr.lower('IĞDIR İSTANBUL')).toBe('ığdır istanbul');
    expect(en.upper('istanbul')).toBe('ISTANBUL');

    expect(en.plural(1, { one: 'day', other: 'days' })).toBe('day');
    expect(en.plural(2, { one: 'day', other: 'days' })).toBe('days');
    expect(tr.plural(2, { one: 'gün', other: 'gün' })).toBe('gün');
  });
});

describe('domain mappers', () => {
  it('localizes stances, events, pillars, heatmap groups, warnings, verdicts, and gate notes in TR', () => {
    const trT = (k: keyof typeof TR_MESSAGES, p?: Record<string, string | number>) => {
      let raw: string = TR_MESSAGES[k] ?? k;
      if (p) {
        for (const [name, val] of Object.entries(p)) {
          raw = raw.replace(new RegExp(`\\{${name}\\}`, 'g'), String(val));
        }
      }
      return raw;
    };

    expect(localizeStance('BULLISH', 'tr', trT)).toBe(TR_MESSAGES['stance.BULLISH']);
    expect(localizeStance('BEARISH', 'tr', trT)).toBe(TR_MESSAGES['stance.BEARISH']);
    expect(localizeSentimentLabel('neutral', 'tr', trT)).toBe(TR_MESSAGES['sentiment.neutral']);
    expect(localizeEventType('supply_disruption', 'tr', trT)).toBe(TR_MESSAGES['event.supply_disruption']);
    expect(localizeDriverCategory('Macro', 'tr', trT)).toBe(TR_MESSAGES['driverCat.Macro']);
    expect(localizePillarLabel('trend_structure', 'Trend Structure', 'tr', trT)).toBe(
      TR_MESSAGES['pillar.trend_structure'],
    );
    expect(localizeHeatmapGroup('Copper Miners', 'tr', trT)).toBe('Bakır Madencileri');
    expect(localizeSystemStatus('healthy', 'tr', trT)).toBe('sağlıklı');
    expect(localizeHorizonLabel('5-day cumulative log return (primary)', 'tr')).toContain('birincil');
    expect(localizeRecentBasis('5 sessions', 'tr', trT)).toBe(
      TR_MESSAGES['focus.basisN'].replace('{n}', '5'),
    );
    expect(
      localizeExplainNotes('Model focus only: variable-selection (VSN) weights reflect focus.', 'tr', trT),
    ).toBe(TR_MESSAGES['focus.notesDefault']);
    expect(
      localizeLongTermMessage('No long-term outlook snapshot available yet.', 'tr', trT),
    ).toBe(TR_MESSAGES['lt.unavailableDefault']);
    expect(
      localizeExhaustionMessage('Supply-disruption headlines are crowded near highs.', 'tr', trT),
    ).toBe(TR_MESSAGES['catalyst.msg.exhaustion']);
    expect(
      localizeConeWarningMessage(
        'Active mine disruption catalyst corroborated across 4 sources.',
        { event_type: 'supply_disruption', distinct_sources: 4 },
        'tr',
        trT,
      ),
    ).toContain('4');
    expect(localizeVerdict('PASS', 'tr')).toBe('GEÇTİ');
    expect(localizeVerdict('KEEP_CHAMPION', 'tr')).toBe('ŞAMPİYON KORUNDU');
    expect(localizeGaugeStatus('WARN', 'tr')).toBe('UYARI');
    expect(localizeGateNote('WeeklyPI80=0.60 outside [0.68, 0.92]', 'tr')).toContain('aralığının dışında');
    expect(localizeGateNote('Missing/invalid weekly_sharpe_ratio', 'tr')).toContain('Eksik / geçersiz');

    // Structured Catalyst Radar formatting (no English regex required)
    const radar = {
      status: 'CATALYST_ACTIVE',
      cone_override_warning: true,
      cone_warning_message: 'ARBITRARY BACKEND MESSAGE',
      exhaustion_warning: true,
      exhaustion_message: 'ARBITRARY EXHAUSTION',
      headline_regime: 'CROWDED_BULL_EXHAUSTION',
      dominant_cluster: {
        event_type: 'supply_disruption',
        label: 'Supply Shock',
        distinct_sources: 5,
        corroborated: true,
      },
    };
    const structuredWarn = formatCatalystWarning(radar, 'tr', trT);
    expect(structuredWarn).toContain('5');
    expect(structuredWarn).not.toContain('ARBITRARY');
    expect(formatCatalystExhaustion(radar, 'tr', trT)).toBe(TR_MESSAGES['catalyst.msg.exhaustion']);

    // Deterministic XAI feature label & description localization
    expect(localizeFeatureLabel('HG_F_ret5', 'Copper Futures · 5-day price change', 'tr')).toBe(
      'Bakır Vadeli · 5 günlük fiyat değişimi',
    );
    expect(localizeFeatureLabel('DX_Y_NYB_ret1', 'US Dollar Index · 1-day price change', 'tr')).toBe(
      'ABD Dolar Endeksi · 1 günlük fiyat değişimi',
    );
    expect(localizeFeatureLabel('FCX_vol_10', 'FCX · 10-day vol', 'tr')).toContain(
      '10 günlük fiyat oynaklığı',
    );
    expect(localizeFeatureDescription('macro_fair_value_zscore', 'EN desc', 'tr')).toContain(
      'makro sepetin',
    );
  });
});

describe('Cuprum Turkish engine', () => {
  const COMMENTARY: CommentaryResponse = {
    symbol: 'HG=F',
    commentary: 'Copper constructive.',
    error: null,
    generated_at: '2026-10-16T21:05:00Z',
    ai_stance: 'BULLISH',
    generation_mode: 'llm',
    sections: {
      synthesis: 'Tight spreads support copper.',
      risks: ['Dollar rebound could cap upside.'],
      opportunities: ['Warehouse draws tighten spreads.'],
      xai_brief: null,
      bias_warning: 'Macro week.',
    },
    companion_state: {
      character: 'Cuprum',
      mood: 'molten_bull',
      stance: 'BULLISH',
      energy: 'charged',
      confidence_band: 'high',
      headline_quote: 'Warm coil.',
      xai_highlights: {
        top_signals: [
          {
            feature: 'DX_Y_NYB_ret1',
            weight: 0.31,
            label: 'US Dollar Index · 1-day price change',
            description: 'A stronger dollar caps copper upside.',
            category: 'Macro',
            time_horizon: '5d',
          },
        ],
        memory_anchors: [{ date: '2026-09-16', weight: 0.03 }],
      },
      cuprum_daily: {
        greeting: 'ENGLISH GREETING SHOULD BE IGNORED',
      },
    },
  };

  it('produces natural Turkish replies, TR percentages, and ignores English daily overrides', () => {
    expect(cleanFeatureLabel('US Dollar Index · 1-day price change', 'DX_Y_NYB_ret1', 'tr')).toBe(
      'ABD Dolar Endeksi',
    );
    expect(signalPhrase('Dollar index', 'Macro', null, 'tr')).toBe('kâğıt rüzgârı');

    const ctx = buildCuprumContext(COMMENTARY, null, null, false, undefined, null, null, 'tr');
    expect(ctx.cuprumDaily).toBeNull();
    expect(ctx.briefing.memory?.month).toBe('Eylül');

    const root = resolveCuprumNode('root', ctx, createCuprumRuntime(), 'tr');
    expect(root?.speech).toContain('kükremenin ortasında');
    expect(root?.speech).not.toContain('ENGLISH');

    const briefing = buildCuprumBriefing(COMMENTARY, null, null, null, null, null, 'tr');
    const wires = composeCuprumReply(
      'wires',
      {
        mood: 'molten_bull',
        energy: 'charged',
        confidence: 'high',
        dataState: 'ready',
        riskCount: 1,
        opportunityCount: 1,
        briefing,
      },
      { bond: 0, turn: 0, freshData: false },
      'tr',
    );
    expect(wires).toContain('ABD Dolar Endeksi');
    expect(wires).toContain('%31,0');

    const longTermReply = composeCuprumReply(
      'long-term',
      {
        mood: 'tempered_neutral',
        energy: 'calm',
        confidence: 'medium',
        dataState: 'ready',
        riskCount: 1,
        opportunityCount: 1,
        briefing: {
          ...briefing,
          longTerm: {
            stances: { '20D': 'BEARISH', '60D': 'BEARISH', '120D': 'BEARISH' },
            activeHorizons: ['20D', '60D', '120D'],
            holdHorizons: [],
            topDriver: null,
            consensusAgreement: 0.7,
          },
        },
      },
      { bond: 0, turn: 0, freshData: false },
      'tr',
    );
    expect(longTermReply).toContain('20D, 60D ve 120D');
    expect(longTermReply).not.toContain('20D ve 60D ve 120D');

    // When translations.tr.cuprum_daily exists, Turkish Cuprum honors localized daily & memory slots.
    const localizedCommentary: CommentaryResponse = {
      ...COMMENTARY,
      translations: {
        tr: {
          headline: 'Bakır beş günde dengeli duruyor.',
          synthesis: 'Stoklar daralırken dolar baskısı sınırlayıcı oluyor.',
          risks: ['Dolar endeksi yükseldi.'],
          opportunities: ['Depo stokları geriledi.'],
          cuprum_daily: {
            mood: 'molten_bull',
            greeting: 'Ocağım bugün Türkçe ısınıyor.',
            worry_reply: 'Kısa vade fırtına sakin, panik gerekmez.',
            memory_notes: { '2026-09-16': 'Eylül ortasında tarife başlıkları öne çıktı.' },
          },
        },
      },
    };
    const trCtx = buildCuprumContext(
      localizedCommentary,
      null,
      null,
      false,
      undefined,
      null,
      null,
      'tr',
    );
    expect(trCtx.cuprumDailyLocalized).toBe(true);
    expect(resolveCuprumNode('root', trCtx, createCuprumRuntime(), 'tr')?.speech).toBe(
      'Ocağım bugün Türkçe ısınıyor.',
    );
    expect(resolveCuprumNode('sense-worry', trCtx, createCuprumRuntime(), 'tr')?.speech).toBe(
      'Kısa vade fırtına sakin, panik gerekmez.',
    );
    expect(resolveCuprumNode('memory:2026-09-16', trCtx, createCuprumRuntime(), 'tr')?.speech).toBe(
      'Eylül ortasında tarife başlıkları öne çıktı.',
    );
  });

  it('renders ResearchBriefPanel with translations.tr and shows TR pending badge on untranslated legacy rows', () => {
    window.localStorage.setItem('cm.locale', 'tr');
    const translated: CommentaryResponse = {
      symbol: 'HG=F',
      commentary: 'EN body',
      error: null,
      generated_at: '2026-12-20T12:00:00Z',
      ai_stance: 'BULLISH',
      generation_mode: 'llm',
      sections: {
        synthesis: 'EN synthesis.',
        risks: ['EN risk'],
        opportunities: ['EN opp'],
      },
      companion_state: {
        character: 'Cuprum',
        mood: 'molten_bull',
        stance: 'BULLISH',
        energy: 'calm',
        confidence_band: 'high',
        headline_quote: 'EN headline',
        cuprum_daily: { headline: 'EN daily headline' },
      },
      translations: {
        tr: {
          headline: 'Türkçe günlük başlık',
          synthesis: 'Bakır beş günlük pencerede dengeli yükseliyor.',
          risks: ['Dolar baskısı sürüyor.'],
          opportunities: ['Depo stokları daralıyor.'],
          bias_warning: 'Veri gecikmesine duyarlıdır.',
        },
      },
    };
    const { rerender } = render(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={translated}
          commentaryLoading={false}
          catalystRadar={null}
        />
      </PreferencesProvider>,
    );
    expect(screen.getByText('Türkçe günlük başlık')).toBeInTheDocument();
    expect(screen.getByText('Bakır beş günlük pencerede dengeli yükseliyor.')).toBeInTheDocument();
    expect(screen.getByText('Dolar baskısı sürüyor.')).toBeInTheDocument();
    expect(screen.getByText('Depo stokları daralıyor.')).toBeInTheDocument();
    expect(screen.queryByText(TR_MESSAGES['brief.trPending'])).not.toBeInTheDocument();

    // Legacy row without translations.tr keeps content visible with TR pending badge and never leaks EN daily headline
    rerender(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={{ ...translated, translations: {} }}
          commentaryLoading={false}
          catalystRadar={null}
        />
      </PreferencesProvider>,
    );
    expect(screen.queryByText('EN daily headline')).not.toBeInTheDocument();
    expect(screen.getByText(TR_MESSAGES['brief.title'])).toBeInTheDocument();
    expect(screen.getByText(TR_MESSAGES['brief.trPending'])).toBeInTheDocument();
  });
});

describe('Turkish localization coverage across UI', () => {
  it('renders AppShell, Radar, ModelReliability, NewsDetailDrawer, SystemPage, skeletons, palette, ticket, Landing, and Cuprum in Turkish', () => {
    window.localStorage.setItem('cm.locale', 'tr');
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    render(
      <QueryClientProvider client={qc}>
        <PreferencesProvider>
          <MemoryRouter initialEntries={['/dashboard']}>
            <AppShell />
            <CopperRadarCard
              opportunities={['Stoklar %4 düştü.']}
              risks={['Dolar +0.8% yükseldi.']}
            />
            <ModelReliability
              metrics={{ weekly_directional_accuracy: 0.56, weekly_sample_count: 140, sharpe_ratio: 0.8 }}
              unavailable={false}
            />
            <NewsDetailDrawer
              item={{
                id: 1,
                raw_id: 1,
                title: 'Test headline',
                description: null,
                url: 'https://example.com',
                channel: 'newsapi',
                publisher: 'Reuters',
                source_feed: null,
                published_at: '2026-12-20T10:00:00Z',
                fetched_at: '2026-12-20T10:05:00Z',
                language: 'en',
                sentiment: {
                  label: 'BULLISH',
                  final_score: 0.5,
                  impact_score_llm: 0.6,
                  confidence: 0.8,
                  relevance: 0.9,
                  event_type: 'supply_disruption',
                  finbert: { pos: 0.7, neu: 0.2, neg: 0.1 },
                  reasoning: 'Supply tightened.',
                  scored_at: '2026-12-20T10:06:00Z',
                  scoring_mode: 'llm',
                  model_name: null,
                  fallback_reason: null,
                },
              }}
              onClose={vi.fn()}
            />
            <SystemPage />
            <DeskCommandPalette open onClose={vi.fn()} onNavigate={vi.fn()} onDeskCommand={vi.fn()} />
            <Tactical5DTicket
              tftAnalysis={null}
              tftDegraded={false}
              tftDegradedMessage=""
              tftSignalDir={null}
              tftSignalLabel="—"
              tftBiasHeadline="—"
              tftReturn={null}
              tftWeeklyQ10={null}
              tftWeeklyQ90={null}
              tftQ10Price={null}
              tftQ90Price={null}
              tftReferencePrice={null}
              tftBaselineIsStale={false}
              tftStalenessDays={0}
              tftAnomaly={false}
              coneSkewRatio={null}
              coneSkewBadge={null}
              tftRiskPips={0}
              qMedianMarkerPct={50}
              qZeroMarkerPct={null}
              volStress={null}
              volStressLabel="Sakin"
              tactical5d={null}
              catalystRadar={null}
              tftQualityGate={null}
              reliabilityUnavailable={false}
            />
            <CuprumCompanionPanel commentary={null} explain={null} />
            <ModelsSkeleton />
            <SystemSkeleton />
            <ValidationSkeleton />
          </MemoryRouter>
        </PreferencesProvider>
      </QueryClientProvider>,
    );

    expect(screen.getByRole('link', { name: 'Masa' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Modeller' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Doğrulama' })).toBeInTheDocument();
    expect(screen.getByText('Bakır Yapısal Radarı')).toBeInTheDocument();
    expect(screen.getByText('Avantajlar')).toBeInTheDocument();
    expect(screen.getByText('Risk Analizi')).toBeInTheDocument();
    expect(screen.getByText('5 Günlük Yön Doğruluğu')).toBeInTheDocument();
    expect(screen.getAllByText('Tam model raporu →').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('HABER İSTİHBARATI')).toBeInTheDocument();
    expect(screen.getByText('Haberi kaynağında oku')).toBeInTheDocument();
    expect(screen.getAllByText('Sistem Durumu').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('Güncellik akışı ve SLA’lar')).toBeInTheDocument();
    expect(screen.getByRole('listbox', { name: 'Komutlar' })).toBeInTheDocument();
    expect(screen.getByText('5 Günlük Karar Bileti')).toBeInTheDocument();
    expect(screen.getByRole('complementary', { name: 'Cuprum asistanı' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Cuprum ile konuş' }));
    expect(screen.getByRole('region', { name: 'Cuprum sohbeti' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Yanıtınız' })).toBeInTheDocument();
  });

  it('renders LandingPage in Turkish when cm.locale=tr', () => {
    window.localStorage.setItem('cm.locale', 'tr');
    render(
      <PreferencesProvider>
        <MemoryRouter initialEntries={['/']}>
          <LandingPage />
        </MemoryRouter>
      </PreferencesProvider>,
    );
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(TR_MESSAGES['landing.heroTitle1']);
    expect(screen.getAllByText(TR_MESSAGES['landing.enterCta']).length).toBeGreaterThanOrEqual(1);
  });

  it('blocks raw JSON/dict leakage in ResearchBriefPanel and uses 24sa/72sa units in TR', () => {
    expect(TR_MESSAGES['brief.clusterCounts']).toContain('24sa');
    expect(TR_MESSAGES['brief.clusterCounts']).toContain('72sa');

    window.localStorage.setItem('cm.locale', 'tr');
    render(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={{
            symbol: 'HG=F',
            commentary: "{'RISKS': ['bad']}",
            error: null,
            generated_at: '2026-12-21T00:00:00Z',
            ai_stance: 'BULLISH',
            generation_mode: 'ifm_k2',
            sections: {
              synthesis: 'Clean English fallback sentence.',
              risks: ['Risk line'],
              opportunities: ['Opportunity line'],
              bias_warning: null,
            },
            translations: {
              tr: {
                headline: '{"mood": "molten_bull"}',
                synthesis: '{"mood": "molten_bull", "greeting": "Günaydın"',
                risks: ["{'RISKS': ['leak']}"],
                opportunities: [],
                bias_warning: null,
              },
            },
          }}
          commentaryLoading={false}
          catalystRadar={null}
        />
      </PreferencesProvider>,
    );

    expect(screen.queryByText(/RISKS/)).not.toBeInTheDocument();
    expect(screen.queryByText(/"mood"/)).not.toBeInTheDocument();
    expect(screen.getByText('Clean English fallback sentence.')).toBeInTheDocument();
  });
});
