// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { NewsIntelligencePanel } from './NewsIntelligencePanel';

const state = vi.hoisted(() => ({ feed: vi.fn(), stats: vi.fn(), heatmap: vi.fn() }));
const lastDrawer = vi.hoisted(() => ({ item: null as any }));
vi.mock('../../hooks/useNews', () => ({
  useNewsFeed: state.feed,
  useNewsStats: state.stats,
  flattenNewsPages: (pages: any[]) => pages?.flatMap(page => page.items) ?? [],
}));
vi.mock('../../hooks/useQueries', () => ({
  useMarketHeatmap: state.heatmap,
}));
vi.mock('./NewsDetailDrawer', () => ({
  default: ({ item }: { item: any }) => {
    lastDrawer.item = item;
    return item ? <div data-testid="mock-news-drawer">{item.title}</div> : null;
  },
}));

beforeEach(() => {
  lastDrawer.item = null;
  vi.stubGlobal('IntersectionObserver', class { observe() {} disconnect() {} });
  state.feed.mockReturnValue({
    data: { pages: [{ items: [], total: 0 }] },
    isLoading: false,
    isFetching: false,
    isFetchingNextPage: false,
    hasNextPage: false,
    refetch: vi.fn(),
  });
  state.stats.mockImplementation((filters: any) => ({
    data: {
      top_publishers: [{ publisher: 'Reuters', count: 2 }],
      channel_distribution: filters.channel === 'newsapi' ? { newsapi: 2 } : { newsapi: 2, google_news: 3 },
    },
  }));
  state.heatmap.mockReturnValue({ data: null });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

it('toggles a publisher off and restores all channels after the distribution narrows', async () => {
  const user = userEvent.setup();
  render(<NewsIntelligencePanel />);
  const publisher = screen.getByRole('button', { name: 'Reuters' });
  await user.click(publisher);
  expect(publisher).toHaveAttribute('aria-pressed', 'true');
  await user.click(publisher);
  expect(publisher).toHaveAttribute('aria-pressed', 'false');
  await user.click(screen.getByRole('button', { name: 'News filters' }));
  await user.click(screen.getByRole('button', { name: 'NewsAPI' }));
  expect(screen.getByRole('button', { name: 'All channels' })).toBeVisible();
  await user.click(screen.getByRole('button', { name: 'All channels' }));
  expect(state.feed.mock.lastCall?.[0].channel).toBe('all');
});

it('debounces search and resets the effective query along with the visible input', async () => {
  const user = userEvent.setup();
  render(<NewsIntelligencePanel />);
  await user.type(screen.getByRole('searchbox', { name: 'Search headlines' }), 'copper');
  await waitFor(() => expect(state.feed.mock.lastCall?.[0].search).toBe('copper'));
  await user.click(screen.getByRole('button', { name: 'Reset filters' }));
  expect(screen.getByRole('searchbox')).toHaveValue('');
  await waitFor(() => expect(state.feed.mock.lastCall?.[0].search).toBeUndefined());
});

const cardItems = (count: number) => Array.from({ length: count }, (_, i) => ({
  id: i + 1,
  raw_id: i + 1,
  title: `QA headline ${i + 1}`,
  description: 'Synthetic article for vertical news wire coverage.',
  url: 'https://example.com/qa',
  channel: 'newsapi',
  publisher: 'QA Publisher A',
  published_at: `2026-05-0${Math.min(9, i + 1)}T12:00:00Z`,
  language: 'en',
  sentiment: { label: 'NEUTRAL', relevance: 0.8, confidence: 0.7, final_score: 0, reasoning: 'Synthetic.', scoring_mode: 'llm' },
}));
const feedWith = (items: ReturnType<typeof cardItems>) => ({
  data: { pages: [{ items, total: items.length }] },
  isLoading: false,
  isFetching: false,
  isFetchingNextPage: false,
  hasNextPage: false,
  refetch: vi.fn(),
});

it('renders a single vertical reverse-chronological wire with no duplicate marquee nodes', () => {
  state.feed.mockReturnValue(feedWith(cardItems(3)));
  render(<NewsIntelligencePanel />);
  expect(document.querySelector('.cm-news-feed-set--duplicate')).not.toBeInTheDocument();
  expect(document.querySelector('.cm-news-feed-track')).not.toBeInTheDocument();
  const buttons = screen.getAllByRole('button', { name: /QA headline/ });
  expect(buttons).toHaveLength(3);
  expect(buttons[0]).toHaveTextContent('QA headline 3');
  expect(buttons[1]).toHaveTextContent('QA headline 2');
  expect(buttons[2]).toHaveTextContent('QA headline 1');
});

it('switches quick time window pills directly from the wire toolbar', async () => {
  const user = userEvent.setup();
  render(<NewsIntelligencePanel />);
  const win24 = screen.getByRole('button', { name: '24h' });
  await user.click(win24);
  expect(win24).toHaveAttribute('aria-pressed', 'true');
  expect(state.feed.mock.lastCall?.[0].since_hours).toBe(24);
});

it('keeps empty-state reset clickable inside the vertical wire', async () => {
  const user = userEvent.setup();
  state.feed.mockReturnValue(feedWith([]));
  render(<NewsIntelligencePanel />);
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search headlines' }), { target: { value: 'no-match' } });
  const reset = screen.getByRole('button', { name: 'Show all headlines' });
  await user.click(reset);
  expect(screen.getByRole('searchbox', { name: 'Search headlines' })).toHaveValue('');
});

it('opens the detail drawer when a vertical wire row is clicked', async () => {
  const user = userEvent.setup();
  state.feed.mockReturnValue(feedWith(cardItems(2)));
  render(<NewsIntelligencePanel />);
  await user.click(screen.getByRole('button', { name: /QA headline 2/ }));
  expect(screen.getByTestId('mock-news-drawer')).toHaveTextContent('QA headline 2');
});

it('renders the refresh status inside the headline count row', () => {
  state.feed.mockReturnValue({ ...feedWith(cardItems(4)), isFetching: true });
  render(<NewsIntelligencePanel />);
  const status = screen.getByRole('status');
  expect(status).toHaveTextContent('Updating headlines');
  const row = document.querySelector('.cm-news-rail-tools');
  if (!row) throw new Error('headline count row not rendered');
  expect(row).toContainElement(status);
  const count = row.querySelector('p');
  if (!count) throw new Error('headline count line not rendered');
  expect(count.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);
});

it('renders neutral stats summary in cool grey with a square glyph matching news cards', () => {
  state.stats.mockReturnValue({
    data: {
      top_publishers: [{ publisher: 'Reuters', count: 2 }],
      channel_distribution: { newsapi: 2 },
      label_distribution: { BULLISH: 41, BEARISH: 23, NEUTRAL: 30 },
    },
  });
  render(<NewsIntelligencePanel />);

  const neutralBadge = screen.getByTitle('Neutral (7d)');
  expect(neutralBadge).toHaveTextContent('■');
  expect(neutralBadge).toHaveTextContent('30');
  expect(neutralBadge.className).toContain('text-[#a3afbf]');
  expect(neutralBadge.className).not.toContain('#dda174');

  expect(screen.getByTitle('Bullish (7d)')).toHaveTextContent('▲');
  expect(screen.getByTitle('Bullish (7d)')).toHaveTextContent('41');
  expect(screen.getByTitle('Bearish (7d)')).toHaveTextContent('▼');
  expect(screen.getByTitle('Bearish (7d)')).toHaveTextContent('23');
});

it('displays latest price changes next to ecosystem tickers from heatmap and copper quote', () => {
  state.heatmap.mockReturnValue({
    data: {
      name: 'Market',
      children: [
        {
          name: 'Copper Miners',
          children: [
            { name: 'FCX', price: 44.2, changePercent: 1.85 },
            { name: 'SCCO', price: 108.5, changePercent: -0.62 },
          ],
        },
        {
          name: 'Macro & Rates',
          children: [{ name: 'DX-Y.NYB', price: 104.1, changePercent: 0.0 }],
        },
      ],
    },
  });
  state.feed.mockReturnValue(
    feedWith([
      {
        ...cardItems(1)[0],
        title: 'Copper futures bounce puts Freeport-McMoRan (FCX), Southern Copper (SCCO), and LME in focus',
        sentiment: {
          label: 'BULLISH',
          relevance: 0.9,
          confidence: 0.85,
          final_score: 0.4,
          reasoning: 'US dollar steady as copper rallies.',
          scoring_mode: 'llm',
        },
      },
    ]),
  );

  render(<NewsIntelligencePanel copperQuote={{ price: 4.52, changePercent: 0.54 }} />);

  const pills = screen.getAllByTestId('news-ecosystem-ticker');
  const bySym = new Map(
    pills.map((el) => [el.querySelector('.cm-news-ticker-pill__sym')?.textContent ?? '', el]),
  );

  expect(bySym.get('HG=F')?.querySelector('.cm-news-ticker-pill__chg')).toHaveTextContent('+0.5%');
  expect(bySym.get('HG=F')?.querySelector('.cm-news-ticker-pill__chg')).toHaveClass('is-bull');

  expect(bySym.get('FCX')?.querySelector('.cm-news-ticker-pill__chg')).toHaveTextContent('+1.9%');
  expect(bySym.get('FCX')?.querySelector('.cm-news-ticker-pill__chg')).toHaveClass('is-bull');
  expect(bySym.get('FCX')).toHaveAttribute('title', 'FCX · 44.20 (+1.9%)');

  expect(bySym.get('SCCO')?.querySelector('.cm-news-ticker-pill__chg')).toHaveTextContent('-0.6%');
  expect(bySym.get('SCCO')?.querySelector('.cm-news-ticker-pill__chg')).toHaveClass('is-bear');

  // LME has no heatmap quote — fails open as plain ticker pill
  expect(bySym.get('LME')?.querySelector('.cm-news-ticker-pill__chg')).toBeNull();
});
