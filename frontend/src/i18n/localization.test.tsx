// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { PreferencesProvider } from '../contexts/PreferencesContext';
import { AppShell } from '../layouts/AppShell';
import { CopperRadarCard } from '../features/dashboard/CopperRadarCard';
import { ModelReliability } from '../features/forecast/ModelReliability';
import { NewsDetailDrawer } from '../features/news/NewsDetailDrawer';
import { SystemPage } from '../pages/SystemPage';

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

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

describe('Turkish localization coverage', () => {
  it('renders AppShell, Radar, ModelReliability, NewsDetailDrawer, and SystemPage in Turkish when cm.locale=tr', () => {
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
    expect(screen.getByText('Tam model raporu →')).toBeInTheDocument();
    expect(screen.getByText('HABER İSTİHBARATI')).toBeInTheDocument();
    expect(screen.getByText('Haberi kaynağında oku')).toBeInTheDocument();
    expect(screen.getByText('Sistem Durumu')).toBeInTheDocument();
    expect(screen.getByText('Güncellik akışı ve SLA’lar')).toBeInTheDocument();
  });
});
