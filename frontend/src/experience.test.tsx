// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';

vi.mock('@vercel/speed-insights/react', () => ({ SpeedInsights: () => null }));
// Keep navigation tests independent of live financial services.
vi.mock('./pages/OverviewPage', () => ({ OverviewPage: () => <h1>Market overview</h1> }));
vi.mock('./pages/ModelsPage', () => ({ ModelsPage: () => <h1>Model intelligence</h1> }));
vi.mock('./pages/ValidationPage', () => ({ ValidationPage: () => <h1>Validation report</h1> }));
vi.mock('./pages/SystemPage', () => ({ SystemPage: () => <h1>System health</h1> }));

beforeEach(() => {
  vi.stubGlobal('matchMedia', (query: string) => ({ matches: query.includes('prefers-reduced-motion'), media: query, addEventListener: vi.fn(), removeEventListener: vi.fn(), addListener: vi.fn(), removeListener: vi.fn() }));
  window.scrollTo = vi.fn();
  window.history.replaceState({}, '', '/');
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Object.defineProperty(window, 'scrollY', { configurable: true, writable: true, value: 0 });
  Object.defineProperty(document.documentElement, 'scrollTop', { configurable: true, writable: true, value: 0 });
});

describe('product introduction and workspace routes', () => {
  it('keeps the introduction useful in reduced motion, identifies sample data, and allows switching upgraded previews', async () => {
    const user = userEvent.setup();
    render(<App/>);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Read the market.');
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('See the structure.');
    expect(document.querySelector('.cm-story--static')).not.toBeNull();
    expect(screen.getAllByText(/Illustrative/i).length).toBeGreaterThanOrEqual(3);
    expect(document.querySelector('[data-news-sequence="market-to-intelligence"]')).not.toBeNull();
    expect(screen.getAllByText('LLM rationale').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Tone scoring').length).toBeGreaterThan(0);
    expect(screen.getAllByRole('link', { name: 'Enter CopperMind' })).toHaveLength(2);
    expect(document.querySelector('.cm-landing-nav')).toBeNull();
    expect(document.querySelector('.cm-evidence-preview')).toBeNull();
    expect(screen.queryByText('Question the result.')).not.toBeInTheDocument();
    expect(document.querySelector('.cm-landing-footer')).toBeNull();
    expect(screen.queryByRole('heading', { name: 'Market overview' })).not.toBeInTheDocument();

    // Interactive upgraded previews inside restored 03c615a landing
    await user.click(screen.getByRole('tab', { name: '60D' }));
    expect(screen.getByText('60D · 1 Quarter')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /Stress Spike/i }));
    expect(screen.getByText('HAR-YZ-Rough · High Stress')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Ask Cuprum' }));
    expect(screen.queryByRole('region', { name: 'Cuprum companion preview' })).not.toBeInTheDocument();
  });
  it('enters the actual dashboard route without completing the story and restores a focus target', async () => {
    const user = userEvent.setup();
    render(<App/>);
    await user.click(screen.getAllByRole('link', { name: 'Enter CopperMind' })[0]);
    expect(await screen.findByRole('heading', { name: 'Market overview' }, { timeout: 15_000 })).toBeInTheDocument();
    expect(window.location.pathname).toBe('/dashboard');
    await waitFor(() => expect(document.getElementById('main-content')).toHaveFocus(), { timeout: 5000 });
    expect(screen.getByRole('navigation', { name: 'Workspace' })).toBeInTheDocument();
    expect(document.querySelector('.cm-story')).toBeNull();
  }, 20_000);
  it.each([['/models', 'Model intelligence'], ['/validation', 'Validation report'], ['/system', 'System health']])('preserves direct navigation to %s', async (path, heading) => {
    window.history.replaceState({}, '', path);
    render(<App/>);
    expect(await screen.findByRole('heading', { name: heading }, { timeout: 8000 })).toBeInTheDocument();
    expect(window.location.pathname).toBe(path);
  }, 15_000);
  it('preserves a query-bearing legacy root link when moving to the dashboard', async () => {
    window.history.replaceState({}, '', '/?symbol=HG%3DF');
    render(<App/>);
    expect(await screen.findByRole('heading', { name: 'Market overview' }, { timeout: 8000 })).toBeInTheDocument();
    expect(window.location.pathname).toBe('/dashboard');
    expect(window.location.search).toBe('?symbol=HG%3DF');
  }, 15_000);
  it('keeps the workspace rail mounted and visible when navigating from a scrolled page', async () => {
    const user = userEvent.setup();
    window.history.replaceState({}, '', '/dashboard');
    Object.defineProperty(window, 'scrollY', { configurable: true, writable: true, value: 350 });
    render(<App/>);

    const workspaceNav = await screen.findByRole('navigation', { name: 'Workspace' }, { timeout: 8000 });
    expect(workspaceNav).toBeVisible();

    await user.click(screen.getByRole('link', { name: 'Models' }));
    expect(await screen.findByRole('heading', { name: 'Model intelligence' }, { timeout: 8000 })).toBeInTheDocument();
    expect(screen.getByRole('navigation', { name: 'Workspace' })).toBe(workspaceNav);
    expect(workspaceNav).toBeVisible();
  }, 15_000);
  it('provides a way out of an unknown URL', () => {
    window.history.replaceState({}, '', '/unknown-view');
    render(<App/>);
    expect(screen.getByRole('heading', { name: 'That page is not here.' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Open dashboard' })).toHaveAttribute('href', '/dashboard');
  });
});
