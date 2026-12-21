// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { PreferencesProvider } from '../../contexts/PreferencesContext';
import { DeskCommandPalette } from './DeskCommandPalette';
import { DeskCommandBar } from './DeskCommandBar';
import { Tactical5DTicket } from './Tactical5DTicket';
import * as api from '../../api';

vi.mock('../../api', async () => {
  const actual = await vi.importActual<typeof import('../../api')>('../../api');
  return {
    ...actual,
    fetchMarketHeatmap: vi.fn(),
    fetchMarketPrices: vi.fn(),
  };
});

beforeEach(() => {
  vi.clearAllMocks();
  window.localStorage.clear();
  document.documentElement.dataset.cmTheme = 'obsidian';
  document.documentElement.lang = 'en';
  let meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (!meta) {
    meta = document.createElement('meta');
    meta.name = 'color-scheme';
    document.head.appendChild(meta);
  }
  meta.content = 'dark';
  vi.mocked(api.fetchMarketHeatmap).mockResolvedValue({
    children: [
      { name: 'GC=F', price: 2945.2, changePercent: 0.85 },
      { name: 'SI=F', price: 32.45, changePercent: -1.1 },
      { name: 'CL=F', price: 69.8, changePercent: 0.42 },
    ],
  });
  vi.mocked(api.fetchMarketPrices).mockResolvedValue({ symbols: {} });
});

afterEach(cleanup);

describe('dashboard upgrades', () => {
  it('contains wheel scroll at palette boundaries without locking body overflow', () => {
    render(
      <PreferencesProvider>
        <DeskCommandPalette
          open
          onClose={vi.fn()}
          onNavigate={vi.fn()}
          onDeskCommand={vi.fn()}
        />
      </PreferencesProvider>,
    );

    const backdrop = document.querySelector('.cm-cmdk-backdrop') as HTMLElement;
    const list = screen.getByRole('listbox', { name: 'Commands' });
    expect(backdrop).toBeInTheDocument();
    expect(document.body.style.overflow).toBe('');

    const outsideWheel = new WheelEvent('wheel', { deltaY: 120, bubbles: true, cancelable: true });
    backdrop.dispatchEvent(outsideWheel);
    expect(outsideWheel.defaultPrevented).toBe(true);

    Object.defineProperty(list, 'scrollTop', { value: 0, configurable: true });
    Object.defineProperty(list, 'clientHeight', { value: 300, configurable: true });
    Object.defineProperty(list, 'scrollHeight', { value: 600, configurable: true });
    const topWheel = new WheelEvent('wheel', { deltaY: -80, bubbles: true, cancelable: true });
    list.dispatchEvent(topWheel);
    expect(topWheel.defaultPrevented).toBe(true);

    Object.defineProperty(list, 'scrollTop', { value: 300, configurable: true });
    const bottomWheel = new WheelEvent('wheel', { deltaY: 80, bubbles: true, cancelable: true });
    list.dispatchEvent(bottomWheel);
    expect(bottomWheel.defaultPrevented).toBe(true);
    expect(document.body.style.overflow).toBe('');
  });

  it('scrolls the command list to keep the active option in view during ArrowDown and ArrowUp navigation', () => {
    render(
      <PreferencesProvider>
        <DeskCommandPalette
          open
          onClose={vi.fn()}
          onNavigate={vi.fn()}
          onDeskCommand={vi.fn()}
        />
      </PreferencesProvider>,
    );

    const list = screen.getByRole('listbox', { name: 'Commands' });
    const options = screen.getAllByRole('option');
    expect(options.length).toBeGreaterThan(8);

    let scrollTop = 0;
    Object.defineProperty(list, 'scrollTop', {
      get: () => scrollTop,
      set: (v: number) => {
        scrollTop = v;
      },
      configurable: true,
    });
    vi.spyOn(list, 'getBoundingClientRect').mockReturnValue({
      top: 100,
      bottom: 300,
      height: 200,
      left: 0,
      right: 400,
      width: 400,
      x: 0,
      y: 100,
      toJSON: () => ({}),
    });

    options.forEach((opt, idx) => {
      vi.spyOn(opt, 'getBoundingClientRect').mockImplementation(() => {
        const top = 110 + idx * 40 - scrollTop;
        return {
          top,
          bottom: top + 36,
          height: 36,
          left: 0,
          right: 400,
          width: 400,
          x: 0,
          y: top,
          toJSON: () => ({}),
        };
      });
    });

    // Navigate down past the visible viewport (200px height -> item 5+ overflows bottom)
    for (let i = 0; i < 8; i += 1) {
      fireEvent.keyDown(window, { key: 'ArrowDown' });
    }
    expect(options[8]).toHaveAttribute('aria-selected', 'true');
    expect(scrollTop).toBeGreaterThan(0);
    const scrolledDownTop = scrollTop;

    // Navigate back up; once active item goes above viewport top, list scrolls up
    for (let i = 0; i < 7; i += 1) {
      fireEvent.keyDown(window, { key: 'ArrowUp' });
    }
    expect(options[1]).toHaveAttribute('aria-selected', 'true');
    expect(scrollTop).toBeLessThan(scrolledDownTop);

    // Reaching index 0 resets scrollTop to 0 so the top group label is visible
    fireEvent.keyDown(window, { key: 'ArrowUp' });
    expect(options[0]).toHaveAttribute('aria-selected', 'true');
    expect(scrollTop).toBe(0);

    // Wrapping from index 0 with ArrowUp scrolls down to the last option
    fireEvent.keyDown(window, { key: 'ArrowUp' });
    expect(options[options.length - 1]).toHaveAttribute('aria-selected', 'true');
    expect(scrollTop).toBeGreaterThan(0);
  });

  it('switches themes (color-scheme meta + dataset) and EN/TR localization across header and ticket', async () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <PreferencesProvider>
            <DeskCommandBar
              symbol="HG=F"
              quotePrice={4.52}
              latestHistoryPrice={4.50}
              livePrice={4.52}
              quoteChange={{ delta: 0.02, percent: 0.44, tone: 'positive' }}
              stressValue="Elevated"
              stressBadge="85%"
              stressTone="copper"
              referenceDate="2026-12-19"
              activeTab="desk"
              onTabChange={vi.fn()}
              isRefreshing={false}
              onRefresh={vi.fn()}
            />
            <Tactical5DTicket
              tftAnalysis={null}
              tftDegraded={false}
              tftDegradedMessage=""
              tftSignalDir={null}
              tftSignalLabel="Unavailable"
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
              volStressLabel="Calm"
              tactical5d={null}
              catalystRadar={null}
              tftQualityGate={null}
              reliabilityUnavailable={false}
            />
          </PreferencesProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    // 5D Bias is removed; Market Stress + MetalsTickerStrip are rendered
    expect(screen.queryByText('5D Bias')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Market stress summary')).toHaveTextContent(/Elevated · 85%/);
    await waitFor(() => {
      expect(screen.getByRole('region', { name: /live metals and commodities ticker/i })).toBeInTheDocument();
    });
    expect(screen.getAllByText('Gold').length).toBeGreaterThanOrEqual(1);

    // Switch EN -> TR (async lazy-loaded TR chunk)
    fireEvent.click(screen.getByRole('button', { name: 'Switch language' }));
    expect(document.documentElement.lang).toBe('tr');
    expect(await screen.findByRole('tab', { name: '5G Masa' })).toBeInTheDocument();
    expect(await screen.findByText('5 Günlük Karar Bileti')).toBeInTheDocument();

    // Switch Theme obsidian -> paper
    fireEvent.click(screen.getByRole('button', { name: 'Tema değiştir' }));
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Açık Kâğıt' }));
    expect(document.documentElement.dataset.cmTheme).toBe('paper');
    expect(document.querySelector('meta[name="color-scheme"]')?.getAttribute('content')).toBe('light');

    // Switch Theme paper -> forge
    fireEvent.click(screen.getByRole('button', { name: 'Tema değiştir' }));
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Sıcak Ocak' }));
    expect(document.documentElement.dataset.cmTheme).toBe('forge');
    expect(document.querySelector('meta[name="color-scheme"]')?.getAttribute('content')).toBe('dark');
  });
});
