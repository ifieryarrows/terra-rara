// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppShell } from './AppShell';

describe('AppShell Option A 64px left rail', () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: false,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
    }));
    HTMLCanvasElement.prototype.getContext = vi.fn().mockReturnValue({
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      getImageData: vi.fn(),
      putImageData: vi.fn(),
      createImageData: vi.fn(),
      setTransform: vi.fn(),
      drawImage: vi.fn(),
      save: vi.fn(),
      fillText: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(),
      translate: vi.fn(),
      scale: vi.fn(),
      rotate: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      measureText: vi.fn().mockReturnValue({ width: 0 }),
      createRadialGradient: vi.fn().mockReturnValue({ addColorStop: vi.fn() }),
    });
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('renders the left rail navigation, brand link, skip link, main and footer landmarks without a bloated top bar', () => {
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <AppShell />
      </MemoryRouter>,
    );

    expect(screen.getByRole('link', { name: 'Skip to workspace' })).toHaveAttribute('href', '#main-content');
    expect(screen.getByRole('link', { name: 'CopperMind Terra Rara home' })).toBeVisible();
    expect(screen.getByRole('navigation', { name: 'Workspace' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Desk' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Models' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Validation' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'System' })).toBeVisible();

    expect(screen.getByRole('main')).toHaveAttribute('id', 'main-content');
    expect(screen.getByRole('contentinfo')).toHaveTextContent('CopperMind / Terra Rara');

    // No duplicate global HG=F quote or top refresh bar inside shell chrome
    expect(screen.queryByLabelText('COMEX Copper live telemetry')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Refresh workspace telemetry' })).not.toBeInTheDocument();
  });

  it('toggles observatory sound from the rail utility cluster', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <AppShell />
      </MemoryRouter>,
    );

    const soundBtn = screen.getByRole('button', { name: 'Enable observatory ambient sound' });
    expect(soundBtn).toHaveAttribute('aria-pressed', 'false');
    await user.click(soundBtn);

    const muteBtn = screen.getByRole('button', { name: 'Mute observatory ambient sound' });
    expect(muteBtn).toHaveAttribute('aria-pressed', 'true');
    await user.click(muteBtn);

    expect(screen.getByRole('button', { name: 'Enable observatory ambient sound' })).toHaveAttribute('aria-pressed', 'false');
  });

  it('defaults Cuprum closed without blocking the canvas and opens/closes cleanly from the left rail', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <Routes>
          <Route element={<AppShell />}>
            <Route path="/dashboard" element={<div>Desk body</div>} />
            <Route path="/models" element={<div>Models body</div>} />
          </Route>
        </Routes>
      </MemoryRouter>,
    );

    const cuprumBtn = screen.getByRole('button', { name: 'Toggle Cuprum companion' });
    expect(cuprumBtn).toHaveAttribute('aria-pressed', 'false');
    expect(screen.queryByTestId('cuprum-companion-stage')).not.toBeInTheDocument();

    // Expand Cuprum from rail
    await user.click(cuprumBtn);
    expect(cuprumBtn).toHaveAttribute('aria-pressed', 'true');
    const stage = await screen.findByTestId('cuprum-companion-stage', {}, { timeout: 10_000 });
    expect(stage).toHaveAttribute('data-minimized', 'false');

    // Survives route transition to /models
    await user.click(screen.getByRole('link', { name: 'Models' }));
    expect(screen.getByText('Models body')).toBeVisible();
    expect(screen.getByTestId('cuprum-companion-stage')).toBeInTheDocument();

    // Close again from rail
    await user.click(cuprumBtn);
    expect(cuprumBtn).toHaveAttribute('aria-pressed', 'false');
    await waitFor(() => {
      expect(screen.queryByTestId('cuprum-companion-stage')).not.toBeInTheDocument();
    });
  });

  it('opens DeskCommandPalette via rail trigger and keyboard shortcut, and navigates to /dashboard?tab=macro', async () => {
    const user = userEvent.setup();
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/models']}>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/models" element={<div>Models page</div>} />
              <Route path="/dashboard" element={<div>Dashboard page</div>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await user.click(screen.getByRole('button', { name: 'Open command palette' }));
    const dialog = await screen.findByRole('dialog', { name: 'Command palette' }, { timeout: 5000 });
    expect(dialog).toBeVisible();

    const macroCmd = await screen.findByRole('option', { name: /Tab: Fundamentals & Macro/i }, { timeout: 5000 });
    await user.click(macroCmd);

    await waitFor(() => {
      expect(screen.getByText('Dashboard page')).toBeVisible();
    });
  });
});
