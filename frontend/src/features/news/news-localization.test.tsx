// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MotionConfig } from 'framer-motion';
import { NewsCard } from './NewsCard';
import { NewsDetailDrawer } from './NewsDetailDrawer';
import type { NewsItem } from '../../types';
import { EN_MESSAGES } from '../../i18n/locales/en';
import { TR_MESSAGES } from '../../i18n/locales/tr';

let mockLocale: 'en' | 'tr' = 'tr';

vi.mock('../../hooks/useNews', () => ({ useNewsDetail: () => ({ data: null }) }));
vi.mock('../../contexts/PreferencesContext', () => ({
  usePreferences: () => ({
    readyLocale: mockLocale,
    locale: mockLocale,
    t: (key: string) => {
      const dict = (mockLocale === 'tr' ? TR_MESSAGES : EN_MESSAGES) as Record<string, string>;
      return dict[key] ?? (EN_MESSAGES as Record<string, string>)[key] ?? key;
    },
    fmt: {
      int: (n: number) => String(n),
      pct: (n: number, d = 0) => `${(n * 100).toFixed(d)}%`,
      num: (n: number, d = 2) => n.toFixed(d),
      relativeTime: () => '2s',
      localDate: () => '21 Ara 16:00',
    },
  }),
}));

afterEach(() => {
  cleanup();
  mockLocale = 'tr';
});

const translatedItem: NewsItem = {
  id: 42,
  raw_id: 1042,
  title: 'Rio Tinto boosts copper futures stake with Freeport-McMoRan deal',
  description: 'A $228M strategic move in Chile.',
  url: 'https://example.com/rio',
  channel: 'google_news',
  publisher: 'Reuters',
  source_feed: 'copper',
  published_at: '2026-12-21T16:00:00Z',
  fetched_at: '2026-12-21T16:05:00Z',
  language: 'en',
  sentiment: {
    label: 'BULLISH',
    final_score: 0.6,
    impact_score_llm: 0.55,
    confidence: 0.82,
    relevance: 0.9,
    event_type: 'supply_disruption',
    finbert: { pos: 0.7, neu: 0.2, neg: 0.1 },
    reasoning: 'Tighter supply supports 5-day upside.',
    scored_at: '2026-12-21T16:06:00Z',
    scoring_mode: 'llm',
    model_name: 'test',
    fallback_reason: null,
  },
  translations: {
    tr: {
      title: 'Rio Tinto bakır vadeli işlemlerindeki payını artırdı',
      description: "Şili'de 228 milyon dolarlık stratejik hamle.",
      reasoning: 'Sıkılaşan arz 5 günlük yükselişi destekliyor.',
    },
  },
};

describe('News Turkish localization', () => {
  it('renders TR translation in NewsCard while preserving English-regex ecosystem ticker pills', () => {
    mockLocale = 'tr';
    render(<NewsCard item={translatedItem} onSelect={() => {}} />);

    expect(screen.getByText('Rio Tinto bakır vadeli işlemlerindeki payını artırdı')).toBeInTheDocument();
    expect(screen.getByText(/Sıkılaşan arz 5 günlük yükselişi destekliyor/i)).toBeInTheDocument();
    const tickers = screen.getAllByTestId('news-ecosystem-ticker').map((el) => el.textContent);
    expect(tickers).toEqual(expect.arrayContaining(['HG=F', 'FCX', 'RIO']));
  });

  it('falls back to English per field when TR translation is missing', () => {
    mockLocale = 'tr';
    const partial: NewsItem = {
      ...translatedItem,
      translations: { tr: { title: 'Sadece başlık Türkçe', description: null, reasoning: null } },
    };
    render(<NewsCard item={partial} onSelect={() => {}} />);
    expect(screen.getByText('Sadece başlık Türkçe')).toBeInTheDocument();
    expect(screen.getByText(/Tighter supply supports/i)).toBeInTheDocument();
  });

  it('keeps original English in NewsCard and NewsDetailDrawer when locale is EN', () => {
    mockLocale = 'en';
    render(
      <MotionConfig reducedMotion="always" transition={{ duration: 0 }}>
        <NewsCard item={translatedItem} onSelect={() => {}} />
        <NewsDetailDrawer item={translatedItem} onClose={() => {}} />
      </MotionConfig>,
    );
    expect(screen.getAllByText(translatedItem.title).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(translatedItem.description!)).toBeInTheDocument();
  });

  it('renders localized title, description, and reasoning in NewsDetailDrawer for TR', () => {
    mockLocale = 'tr';
    render(
      <MotionConfig reducedMotion="always" transition={{ duration: 0 }}>
        <NewsDetailDrawer item={translatedItem} onClose={() => {}} />
      </MotionConfig>,
    );
    expect(screen.getByText('Rio Tinto bakır vadeli işlemlerindeki payını artırdı')).toBeInTheDocument();
    expect(screen.getByText("Şili'de 228 milyon dolarlık stratejik hamle.")).toBeInTheDocument();
    expect(screen.getByText('Sıkılaşan arz 5 günlük yükselişi destekliyor.')).toBeInTheDocument();
  });
});
