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
import { LongTermOutlookPanel } from '../forecast/LongTermOutlookPanel';
import { buildStructuralTakeaways } from './structuralTakeaways';
import { localizeLongTermDriverLabel, localizePillarSummary } from '../../i18n/domain';
import { TR_MESSAGES } from '../../i18n/locales/tr';
import { loadLocale } from '../../i18n/translations';
import { buildCuprumContext, createCuprumRuntime, resolveCuprumNode } from '../../utils/cuprumDialogue';
import type { CommentaryResponse, ExplainResponse, HistoryDataPoint, LongTermMacroScorecard, LongTermOutlookResponse, NewsItem, TFTAnalysisResponse } from '../../types';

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

  it('renders interactive quantified 5D brief rows and moves biasWarning into a footnote', () => {
    const onAsk = vi.fn();
    const commentary = {
      symbol: 'HG=F',
      commentary: 'Desk brief.',
      ai_stance: 'BULLISH',
      generation_mode: 'ifm_k2',
      sections: {
        synthesis: 'Range-bound tactical posture with supply catalyst.',
        opportunities: ['Supply-disruption catalyst severity 0.85 led by Reko Diq.'],
        risks: ['Elevated trailing volatility at 77.2% percentile.'],
        bias_warning: 'Crowded bullish flow can unwind quickly.',
      },
    } as unknown as CommentaryResponse;

    render(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={commentary}
          commentaryLoading={false}
          catalystRadar={null}
          onAskCuprum={onAsk}
        />
      </PreferencesProvider>,
    );

    const oppBtn = screen.getByRole('button', { name: /Supply-disruption catalyst/i });
    const riskBtn = screen.getByRole('button', { name: /Elevated trailing volatility/i });
    expect(screen.getByText('77.2%').tagName).toBe('STRONG');
    fireEvent.click(oppBtn);
    expect(onAsk).toHaveBeenCalledWith('catalyst');
    fireEvent.click(riskBtn);
    expect(onAsk).toHaveBeenCalledWith('sense-worry');
    const note = screen.getByRole('note');
    expect(note).toHaveClass('cm-brief-footnote');
    expect(note).toHaveTextContent('Crowded bullish flow');
  });

  it('pairs concise synthesis with deterministic Desk Pulse rows in ResearchBriefPanel', () => {
    const commentary = {
      symbol: 'HG=F',
      commentary: 'Desk brief.',
      ai_stance: 'BULLISH',
      generation_mode: 'ifm_k2',
      sections: {
        synthesis: 'Supply disruption headlines support near-term copper while longer horizons stay cautious.',
        opportunities: [],
        risks: [],
        bias_warning: null,
      },
    } as unknown as CommentaryResponse;

    render(
      <PreferencesProvider>
        <ResearchBriefPanel
          commentary={commentary}
          commentaryLoading={false}
          catalystRadar={null}
          deskPulse={[
            { id: 'posture', label: '5D Posture', value: 'Slight Bullish', tone: 'good' },
            { id: 'volatility', label: 'Volatility', value: 'Elevated · Cooling', tone: 'copper' },
            { id: 'news', label: 'News Flow', value: 'Bullish · 200 stories', tone: 'good' },
            { id: 'lead', label: 'Lead Focus', value: 'Commodity FX · 31%', tone: 'neutral' },
          ]}
        />
      </PreferencesProvider>,
    );

    const pulse = screen.getByTestId('desk-brief-pulse');
    expect(pulse).toHaveTextContent('5D Posture');
    expect(pulse).toHaveTextContent('Elevated · Cooling');
    expect(pulse).toHaveTextContent('Commodity FX · 31%');
  });

  it('renders localized TR invalidation strip and horizon-aware structural brief without 5D copy', async () => {
    await loadLocale('tr');
    window.localStorage.setItem('cm.locale', 'tr');
    const ltData = {
      status: 'ok',
      symbol: 'HG=F',
      as_of_date: '2026-12-21',
      generated_at: '2026-12-21T20:00:00Z',
      model_version: 'lt_committee_v5',
      source: 'snapshot',
      current_price: 5.49,
      available_horizons: ['20D', '60D'],
      default_horizon: '20D',
      horizons: {
        '20D': {
          horizon_key: '20D',
          horizon_label: '1 Month (20D)',
          horizon_days: 20,
          horizon_weeks: 4,
          target_date: '2027-01-18',
          reference_price: 5.49,
          target_price_q50: 5.40,
          expected_return: -0.017,
          expected_return_pct: -1.7,
          expected_log_return: -0.017,
          price_q10: 5.04,
          price_q25: 5.21,
          price_q75: 5.70,
          price_q90: 5.90,
          return_q10: -0.082,
          return_q25: -0.051,
          return_q75: 0.038,
          return_q90: 0.074,
          stance: 'BEARISH',
          signal_active: true,
          invalidation_trigger: 'Reverses above $5.70 (+3.8%) or if Copper / Gold 2Y Regime Z turns supportive.',
          prob_bullish: 0.25,
          prob_neutral: 0.41,
          prob_bearish: 0.34,
          conviction: 0.49,
          conviction_label: 'MEDIUM',
          regime_threshold_pct: 3.05,
          components: {
            macro_ridge_return: -0.01,
            macro_ridge_weight: 0.3,
            theta_damped_return: 0.004,
            theta_weight: 0.0,
            tabm_quantile_return: -0.023,
            tabm_weight: 0.5,
            lgbm_quantile_return: -0.013,
            tree_weight: 0.2,
            realized_vol_annualized: 0.22,
            horizon_vol: 0.06,
            cqr_q10_width: 0.07,
            cqr_q90_width: 0.09,
          },
          key_drivers: [
            { feature: 'hg_gc_z104', label: 'Copper / Gold 2Y Regime Z', pillar: 'cross_asset_confirmation', z_score: 0.4, contribution_return: -0.019, direction: 'BEARISH' },
            { feature: 'hg_sma40w_ratio', label: 'Copper vs 40W Trend', pillar: 'trend_structure', z_score: -0.6, contribution_return: 0.011, direction: 'BULLISH' },
          ],
        },
        '60D': {
          horizon_key: '60D',
          horizon_label: '1 Quarter (60D)',
          horizon_days: 60,
          horizon_weeks: 12,
          target_date: '2027-03-15',
          reference_price: 5.49,
          target_price_q50: 5.54,
          expected_return: 0.008,
          expected_return_pct: 0.8,
          expected_log_return: 0.008,
          price_q10: 4.98,
          price_q25: 5.29,
          price_q75: 5.88,
          price_q90: 6.14,
          return_q10: -0.092,
          return_q25: -0.037,
          return_q75: 0.071,
          return_q90: 0.118,
          stance: 'NEUTRAL',
          signal_active: false,
          invalidation_trigger: 'Wait for breakout outside $5.29–$5.88 or decisive shift in 10Y Real Yield 26W Change.',
          prob_bullish: 0.3,
          prob_neutral: 0.43,
          prob_bearish: 0.27,
          conviction: 0.14,
          conviction_label: 'LOW',
          regime_threshold_pct: 5.34,
          components: {
            macro_ridge_return: 0.032,
            macro_ridge_weight: 0.3,
            theta_damped_return: 0.009,
            theta_weight: 0.15,
            tabm_quantile_return: 0.0,
            tabm_weight: 0.3,
            lgbm_quantile_return: 0.012,
            tree_weight: 0.25,
            realized_vol_annualized: 0.22,
            horizon_vol: 0.1,
            cqr_q10_width: 0.1,
            cqr_q90_width: 0.1,
          },
          key_drivers: [
            { feature: 'real_yield_chg26', label: '10Y Real Yield 26W Change', pillar: 'usd_macro', z_score: 0.2, contribution_return: -0.008, direction: 'BEARISH' },
          ],
        },
      },
      macro_scorecard: {
        composite_score: -0.42,
        composite_stance: 'BEARISH',
        pillars: {
          trend_structure: { key: 'trend_structure', label: 'Trend Structure', score: -0.7, score_pct: 15, stance: 'BEARISH', summary: 'Trading below 40W structural trend', metrics: [{ name: 'Price vs 40W Trend', value: -0.11, formatted_value: '-11.1%', signal: 'BEARISH' }] },
          usd_macro: { key: 'usd_macro', label: 'USD & Macro', score: -0.5, score_pct: 25, stance: 'BEARISH', summary: 'Strong dollar, high real yields, or tighter credit weigh on metals', metrics: [{ name: '10Y Real Yield 12W Chg', value: -0.1, formatted_value: '-0.10 pp', signal: 'BULLISH' }] },
          china_industrial_demand: { key: 'china_industrial_demand', label: 'China & Industrial Demand', score: -0.6, score_pct: 20, stance: 'BEARISH', summary: 'Muted China demand, FX, or trade-cycle drag', metrics: [] },
        },
      },
      validation: {},
      message: null,
    } as unknown as LongTermOutlookResponse;

    const fiveDayCommentary = {
      symbol: 'HG=F',
      commentary: '',
      sections: {
        opportunities: ['UNIQUE_5D_COPY_SHOULD_NOT_APPEAR'],
        risks: ['ANOTHER_5D_RISK_COPY'],
        bias_warning: 'UNIQUE_5D_BIAS_WARNING',
      },
    } as unknown as CommentaryResponse;

    try {
      expect(localizeLongTermDriverLabel('oecd_us_cli', 'OECD US Composite Leading Indicator', 'tr')).toBe('ABD OECD Öncü Göstergesi');
      expect(localizePillarSummary('Trading below 40W structural trend', 'tr')).toBe('40 haftalık yapısal trendin altında işlem görüyor');
      const takeaways = buildStructuralTakeaways(
        ltData.horizons['20D'],
        ltData.macro_scorecard,
        'tr',
        (key) => TR_MESSAGES[key] ?? key,
      );
      expect(takeaways.headwinds.some((item) => item.text.includes('3/3') || item.text.includes("3'ü"))).toBe(true);
      expect([...takeaways.tailwinds, ...takeaways.headwinds].every((item) => !item.text.includes('σ'))).toBe(true);

      render(
        <PreferencesProvider>
          <LongTermOutlookPanel data={ltData} commentary={fiveDayCommentary} />
        </PreferencesProvider>,
      );

      expect(await screen.findByTestId('lt-invalidation-trigger')).toHaveTextContent('İptal Eşiği');
      expect(screen.getByTestId('lt-invalidation-trigger')).toHaveTextContent('Bakır / Altın 2Y Rejim Dengesi');
      expect(screen.getByTestId('lt-invalidation-trigger')).not.toHaveTextContent('Reverses above');

      const brief = screen.getByTestId('radar-structural-brief');
      expect(brief).toHaveTextContent('Bakır / Altın 2Y Rejim Dengesi');
      expect(brief).not.toHaveTextContent('UNIQUE_5D_COPY_SHOULD_NOT_APPEAR');
      expect(brief).not.toHaveTextContent('UNIQUE_5D_BIAS_WARNING');
      expect(screen.getByText('Fiyat / 40H Trend')).toBeVisible();

      fireEvent.click(screen.getByRole('tab', { name: /1 Çeyrek \(60G\)|1 Quarter/i }));
      expect(screen.getByTestId('lt-invalidation-trigger')).toHaveTextContent('Kırılım Eşiği');
      expect(screen.getByTestId('lt-invalidation-trigger')).toHaveTextContent('10Y Reel Faiz 26H Değişimi');
      expect(screen.getByTestId('lt-invalidation-trigger')).not.toHaveTextContent('Wait for breakout');
      expect(screen.getByTestId('radar-structural-brief')).toHaveTextContent('10Y Reel Faiz 26H Değişimi');
    } finally {
      window.localStorage.removeItem('cm.locale');
    }
  });
});
