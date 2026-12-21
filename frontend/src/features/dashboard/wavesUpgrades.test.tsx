// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { PreferencesProvider } from '../../contexts/PreferencesContext';
import { CuprumProvider } from '../../contexts/CuprumContext';
import { preparePriceChart } from '../forecast/chart-data';
import { CopperRadarCard } from './CopperRadarCard';
import { ResearchBriefPanel } from './ResearchBriefPanel';
import { NewsCard } from '../news/NewsCard';
import { ModelFocusPanel } from '../../components/ModelFocusPanel';
import { SystemPage } from '../../pages/SystemPage';
import { buildCuprumContext, createCuprumRuntime, resolveCuprumNode } from '../../utils/cuprumDialogue';
import type { CommentaryResponse, ExplainResponse, HistoryDataPoint, LongTermMacroScorecard, NewsItem, TFTAnalysisResponse } from '../../types';

vi.mock('../../hooks/useQueries', () => ({
  useSystemStatus: () => ({
    data: { status: 'healthy', db_type: 'postgres', redis_ok: true, models_found: 3 },
    isLoading: false,
    isError: false,
    isFetching: false,
    refetch: vi.fn(),
  }),
}));

afterEach(cleanup);

describe('approved waves 1-5 upgrades', () => {
  it('Wave 1: builds non-straddling directional quantile corridor on active Tactical v8 calls', () => {
    const history: HistoryDataPoint[] = [
      { date: '2026-12-10', price: 5.0, sentiment_index: null, sentiment_news_count: null },
      { date: '2026-12-11', price: 5.05, sentiment_index: null, sentiment_news_count: null },
    ];
    const forecast = {
      prediction: {
        reference_price: 5.05,
        reference_price_date: '2026-12-11',
        daily_forecasts: [
          { day: 5, forecast_date: '2026-12-18', price_median: 5.07, price_q10: 4.85, price_q25: 4.96, price_q75: 5.19, price_q90: 5.31 },
        ],
      },
    } as TFTAnalysisResponse;

    const bull = preparePriceChart(history, forecast, 30, { stance: 'BULLISH', signal_active: true });
    expect(bull.corridorMode).toBe('bull_target');
    expect(bull.horizonRow?.directionalCorridorRange).toEqual([0.5 * (5.07 + 5.19), 5.19]);
    expect(bull.horizonRow!.directionalCorridorRange![0]).toBeGreaterThan(5.05);

    const bear = preparePriceChart(history, forecast, 30, { stance: 'BEARISH', signal_active: true });
    expect(bear.corridorMode).toBe('bear_target');
    expect(bear.horizonRow?.directionalCorridorRange).toEqual([4.96, 0.5 * (5.07 + 4.96)]);
    expect(bear.horizonRow!.directionalCorridorRange![1]).toBeLessThan(5.05);

    const hold = preparePriceChart(history, forecast, 30, { stance: 'RANGE_BOUND', signal_active: false });
    expect(hold.corridorMode).toBe('hold_zone');
    expect(hold.horizonRow?.directionalCorridorRange).toEqual([4.96, 5.19]);
  });

  it('Wave 2: renders organic Bezier radar, Numbers metrics tab, and always-visible quantified checks', () => {
    const scorecard: LongTermMacroScorecard = {
      composite_score: 0.4,
      composite_stance: 'BULLISH',
      pillars: {
        trend_structure: {
          key: 'trend_structure',
          label: 'Trend Structure',
          score: 0.5,
          score_pct: 75,
          stance: 'BULLISH',
          summary: 'Constructive trend.',
          metrics: [{ name: 'HG/SMA200', value: 1.04, formatted_value: '+4.0%', signal: 'BULLISH' }],
        },
        usd_macro: { key: 'usd_macro', label: 'USD & Macro', score: 0.1, score_pct: 55, stance: 'NEUTRAL', summary: 'Flat.', metrics: [] },
        physical_positioning: { key: 'physical_positioning', label: 'Physical', score: 0.3, score_pct: 65, stance: 'BULLISH', summary: 'Tight.', metrics: [] },
      },
    };
    render(
      <PreferencesProvider>
        <CopperRadarCard
          scorecard={scorecard}
          opportunities={['Upside skew +14.2% on tight LME stocks.', 'Copper ETF inflows +6.5%.', 'Extra third reward item.']}
          risks={['Strong USD could drag -3.1%.']}
        />
      </PreferencesProvider>,
    );

    expect(screen.getByTestId('copper-radar-polygon').tagName.toLowerCase()).toBe('path');
    expect(screen.getByText('+14.2%').tagName.toLowerCase()).toBe('strong');
    expect(screen.getByText('Extra third reward item.')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'See all checks' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Numbers' }));
    const nums = screen.getByTestId('copper-radar-numbers');
    expect(within(nums).getByText('HG/SMA200')).toBeVisible();
    expect(within(nums).getByText('+4.0%')).toBeVisible();
  });

  it('renders ResearchBriefPanel expanded directly with no Expand/Compact toggle', () => {
    const commentary = {
      symbol: 'HG=F',
      commentary: 'Long synthesis body.',
      ai_stance: 'BULLISH',
      generation_mode: 'ifm_k2',
      sections: {
        synthesis: 'A'.repeat(280),
        opportunities: ['Opp 1', 'Opp 2', 'Opp 3'],
        risks: ['Risk 1', 'Risk 2', 'Risk 3'],
        bias_warning: null,
      },
    } as unknown as CommentaryResponse;

    render(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={commentary}
          commentaryLoading={false}
          catalystRadar={null}
        />
      </PreferencesProvider>,
    );

    expect(screen.getByTestId('research-brief-panel')).not.toHaveClass('cm-brief-layout--compact');
    expect(screen.queryByRole('button', { name: /expand|compact/i })).not.toBeInTheDocument();
    expect(screen.getByText('Opp 3')).toBeVisible();
    expect(screen.getByText('Risk 3')).toBeVisible();
  });

  it('Wave 3: displays semantic catalyst badge, ecosystem tickers, and impact severity pill', () => {
    const item: NewsItem = {
      id: 42,
      raw_id: 1,
      title: 'Freeport-McMoRan flags supply disruption affecting LME copper stocks',
      description: null,
      url: 'https://example.com/news/42',
      publisher: 'Reuters',
      channel: 'google_news',
      source_feed: null,
      published_at: new Date().toISOString(),
      fetched_at: new Date().toISOString(),
      language: 'en',
      sentiment: {
        label: 'BULLISH',
        final_score: 0.8,
        impact_score_llm: 0.78,
        confidence: 0.85,
        relevance: 0.92,
        event_type: 'supply_disruption',
        finbert: { pos: 0.8, neu: 0.15, neg: 0.05 },
        reasoning: 'Tighter FCX concentrate flow supports HG=F near-term balance.',
        scored_at: new Date().toISOString(),
        scoring_mode: 'llm',
        model_name: null,
        fallback_reason: null,
      },
    };
    render(<NewsCard item={item} onSelect={vi.fn()} />);

    expect(screen.getByText('Supply Shock')).toBeVisible();
    expect(screen.getByText('+0.78')).toBeVisible();
    const tickers = screen.getAllByTestId('news-ecosystem-ticker').map((el) => el.textContent);
    expect(tickers).toEqual(expect.arrayContaining(['FCX', 'LME', 'HG=F']));
  });

  it('Wave 4: renders proportional attribution ribbon and resolves Cuprum memory:YYYY-MM-DD notes', () => {
    const explain: ExplainResponse = {
      schema_version: 1,
      symbol: 'HG=F',
      reference_price_date: '2026-12-18',
      generated_at: '2026-12-19T00:00:00Z',
      run_id: 'r1',
      model: { checkpoint: 'c.ckpt', trained_at: null },
      horizon: { label: '5D', days: 5 },
      layout_hash: { encoder: 'a', decoder: 'b', static: 'c' },
      variable_selection: {
        method: 'vsn',
        encoder: [
          { feature: 'f1', weight: 0.5, label: 'Copper 5D Ret', description: '', category: 'Momentum', time_horizon: 'short' },
          { feature: 'f2', weight: 0.3, label: 'Macro Z-Score', description: '', category: 'Macro', time_horizon: 'short' },
        ],
        decoder: [],
        static: [],
      },
      attention: {
        method: 'tft_attention',
        step: { kind: 'first_forecast_day', horizon_index: 0 },
        window: { start: '2026-12-10', end: '2026-12-12', days: 3 },
        top_days: [],
        series: [
          { date: '2026-12-10', weight: 0.2 },
          { date: '2026-12-11', weight: 0.5 },
          { date: '2026-12-12', weight: 0.3 },
        ],
      },
      notes: 'Non-causal focus.',
    };
    render(
      <PreferencesProvider>
        <CuprumProvider>
          <ModelFocusPanel data={explain} />
        </CuprumProvider>
      </PreferencesProvider>,
    );
    expect(screen.getByTestId('encoder-attribution-ribbon')).toBeInTheDocument();
    expect(screen.getByTestId('ask-cuprum-memory-btn')).toBeVisible();

    const ctx = buildCuprumContext(
      {
        symbol: 'HG=F',
        commentary: '',
        error: null,
        ai_stance: 'BULLISH',
        generated_at: '2026-12-19T00:00:00Z',
        companion_state: {
          character: 'Cuprum',
          mood: 'molten_bull',
          stance: 'BULLISH',
          energy: 'calm',
          confidence_band: 'medium',
          headline_quote: 'Steady tone.',
          cuprum_daily: {
            memory_notes: { '2026-12-11': 'Tariff headlines sparked heavy volatility on December 11.' },
          },
        },
      },
      explain,
      null,
    );
    const resolved = resolveCuprumNode('memory:2026-12-11', ctx, createCuprumRuntime());
    expect(resolved?.speech).toBe('Tariff headlines sparked heavy volatility on December 11.');
  });

  it('Wave 5: switches SystemPage to starlit Changelog tab with interactive star dots', () => {
    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/system']}>
          <PreferencesProvider>
            <SystemPage />
          </PreferencesProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    fireEvent.click(screen.getByRole('tab', { name: 'Changelog' }));
    expect(screen.getByTestId('system-changelog')).toBeInTheDocument();
    const starBtn = screen.getByRole('button', { name: '2026-12-19 v2.8', pressed: false });
    fireEvent.click(starBtn);
    expect(starBtn).toHaveAttribute('aria-pressed', 'true');
  });

  it('shows corroborated multi-source badge and bolded quant metrics on NewsCard', () => {
    const item: NewsItem = {
      id: 99,
      raw_id: 2,
      title: 'Chile strike trims output 4.5% across 3 mines',
      description: null,
      url: 'https://example.com/news/99',
      publisher: 'Bloomberg',
      channel: 'newsapi',
      source_feed: null,
      published_at: new Date().toISOString(),
      fetched_at: new Date().toISOString(),
      language: 'en',
      sentiment: {
        label: 'BULLISH',
        final_score: 0.72,
        impact_score_llm: 0.65,
        confidence: 0.88,
        relevance: 0.9,
        event_type: 'supply_disruption',
        finbert: { pos: 0.75, neu: 0.2, neg: 0.05 },
        reasoning: 'Output fell 4.5% and inventories dropped 12kt inside 24h.',
        scored_at: new Date().toISOString(),
        scoring_mode: 'llm',
        model_name: null,
        fallback_reason: null,
      },
    };
    render(
      <PreferencesProvider>
        <NewsCard item={item} onSelect={vi.fn()} corroboratedSources={4} />
      </PreferencesProvider>,
    );
    expect(screen.getByTestId('news-corroborated-badge')).toHaveTextContent('Corroborated · 4 src');
    expect(screen.getByText('4.5%').tagName).toBe('STRONG');
    expect(screen.getByText('12kt').tagName).toBe('STRONG');
  });

  it('shows floating vertex tooltip and jumps from Data pillar link to focused Numbers group', () => {
    render(
      <PreferencesProvider>
        <CopperRadarCard
          scorecard={{
            composite_score: 0.35,
            composite_stance: 'BULLISH',
            pillars: {
              trend_structure: {
                key: 'trend_structure',
                label: 'Trend Structure',
                score: 0.4,
                score_pct: 70,
                stance: 'BULLISH',
                summary: 'Price sits +3.2% above SMA20.',
                metrics: [
                  { name: 'SMA20 Spread', value: 0.032, formatted_value: '+3.2%', signal: 'BULLISH' },
                ],
              },
            },
          }}
        />
      </PreferencesProvider>,
    );
    const vertex = screen.getByTestId('radar-vertex-trend_structure');
    fireEvent.mouseEnter(vertex);
    expect(screen.getByTestId('radar-vertex-tooltip')).toHaveTextContent('Trend Structure');
    expect(screen.getByTestId('radar-vertex-tooltip')).toHaveTextContent('70/100');

    fireEvent.click(screen.getByRole('button', { name: 'Data' }));
    fireEvent.click(screen.getByRole('button', { name: 'Trend Structure' }));
    expect(screen.getByTestId('copper-radar-numbers')).toBeInTheDocument();
    expect(screen.getByTestId('radar-numbers-group-trend_structure')).toHaveClass('is-focused');
  });
});
