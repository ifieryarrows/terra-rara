// @vitest-environment jsdom
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ModelsPage } from './pages/ModelsPage';
import { ValidationPage } from './pages/ValidationPage';
import { SystemPage } from './pages/SystemPage';
import { ViewState } from './components/ui/ViewState';
import { ThresholdGauge } from './features/evidence/ThresholdGauge';
import { SystemSkeleton } from './components/skeletons/SystemSkeleton';

const hooks = vi.hoisted(() => ({
  model: vi.fn(),
  validation: vi.fn(),
  health: vi.fn(),
  longTerm: vi.fn(),
}));
vi.mock('./hooks/useQueries', () => ({
  useTftModelSummary: hooks.model,
  useBacktestReport: hooks.validation,
  useSystemStatus: hooks.health,
  useLongTermOutlook: hooks.longTerm,
}));
const result = (data: unknown) => ({ data, isLoading: false, isFetching: false, isError: false, refetch: vi.fn() });
beforeEach(() => {
  vi.clearAllMocks();
  hooks.longTerm.mockReturnValue(result(undefined));
});
afterEach(cleanup);

describe('workspace evidence and disclosure', () => {
  it('makes loading states visibly active without changing their content contract', () => {
    render(<ViewState kind="loading" title="Loading workspace" description="Retrieving the latest data."/>);
    const status = screen.getByRole('status');
    expect(status).toHaveAttribute('aria-busy', 'true');
    expect(status.querySelector('.cm-state-icon')).toHaveClass('cm-state-icon--loading');
    expect(status.querySelectorAll('.cm-state-skeleton span')).toHaveLength(3);
  });

  it('keeps weekly evidence primary and exposes the daily diagnostics on request', async () => {
    hooks.model.mockReturnValue(result({ metrics: { weekly_directional_accuracy: .54, weekly_sample_count: 100, directional_accuracy: .49 } }));
    render(<ModelsPage/>);
    expect(screen.getByText('54.00%')).toBeVisible();
    expect(screen.getByText('Daily Directional Accuracy')).not.toBeVisible();
    await userEvent.click(screen.getByText('Daily diagnostics'));
    expect(screen.getByText('Daily Directional Accuracy')).toBeVisible();
    expect(screen.getByText('49.00%')).toBeVisible();
    expect(screen.getByText(/gate ≥ 45%/)).toBeVisible();
  });

  it('renders passing 5-year weekly metrics with quality-gate-aligned thresholds and positive tones', () => {
    hooks.model.mockReturnValue(
      result({
        metrics: {
          weekly_sample_count: 186,
          weekly_directional_accuracy: 0.5108,
          weekly_magnitude_ratio: 0.087,
          weekly_sharpe_ratio_hac: 0.284,
          weekly_pi80_coverage: 0.7634,
        },
      }),
    );
    render(<ModelsPage />);
    expect(screen.getByText(/gate ≥ 47%/)).toBeVisible();
    expect(screen.getByText(/gate \[0\.02, 2\.50\]/)).toBeVisible();
    const daValue = screen.getByText('Weekly Directional Accuracy').closest('.cm-metric')!.querySelector('.cm-metric-value')!;
    const mrValue = screen.getByText('Weekly Magnitude Ratio').closest('.cm-metric')!.querySelector('.cm-metric-value')!;
    const sharpeValue = screen.getByText('Weekly Sharpe Ratio').closest('.cm-metric')!.querySelector('.cm-metric-value')!;
    expect(daValue).toHaveClass('cm-tone-good');
    expect(mrValue).toHaveClass('cm-tone-good');
    expect(sharpeValue).toHaveClass('cm-tone-good');
  });

  it('renders existing rolling-window report fields and preserves real zero values', () => {
    hooks.validation.mockReturnValue(result({ summary_metrics: { mean_da: 0, mean_sharpe: 0, mean_mae: .018, mean_vr: 1.1 }, window_metrics: [{ da: 0, sharpe: 0, mae: .02 }], theta_comparison: { tft_da: 0, theta_da: .5, tft_mae: .018 } }));
    render(<ValidationPage/>);
    expect(screen.getAllByText('0.00%')).toHaveLength(3);
    expect(screen.getByText('50.00%')).toBeVisible();
    expect(screen.getByRole('heading', { name: 'Against the Theta baseline' })).toBeVisible();
    const mae = within(screen.getAllByRole('row').find(row => row.textContent?.startsWith('MAE'))!);
    expect(mae.getByText('0.0180')).toBeVisible();
    expect(mae.getByText('—')).toBeVisible();
  });

  it('does not label an unrelated comparison payload as Theta metrics', () => {
    hooks.validation.mockReturnValue(result({ summary_metrics: {}, theta_comparison: { tft_better_mae: false } }));
    render(<ValidationPage/>);
    expect(screen.queryByRole('heading', { name: 'Against the Theta baseline' })).not.toBeInTheDocument();
    expect(screen.getByText('Comparison report details')).toBeVisible();
  });

  it('retains retry and the validation error state', async () => {
    const retry = vi.fn();
    hooks.validation.mockReturnValue({ ...result(undefined), isError: true, refetch: retry });
    render(<ValidationPage/>);
    expect(screen.getByRole('alert')).toHaveTextContent('could not be loaded');
    await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it('does not fabricate a free pipeline or zero models from absent health fields', () => {
    hooks.health.mockReturnValue(result({}));
    render(<SystemPage/>);
    const row = screen.getByText('Trained models on disk').closest('.cm-status-row')!;
    expect(row).toHaveTextContent('—');
    expect(screen.getByText('Pipeline lock').closest('.cm-status-row')).toHaveTextContent('unknown');
    expect(screen.queryByText('free')).not.toBeInTheDocument();
  });

  // New evidence & observability tests
  it('renders ThresholdGauge status tags, bounds, and scaleX fill', () => {
    render(
      <ThresholdGauge
        value={0.55}
        domain={[0.3, 0.7]}
        min={0.47}
        tick={0.47}
        status="PASS"
        lowLabel="30%"
        highLabel="70%"
        ariaLabel="Weekly DA gauge pass"
      />,
    );
    const gauge = screen.getByRole('img', { name: 'Weekly DA gauge pass' });
    expect(within(gauge).getByText('PASS')).toBeVisible();
    expect(within(gauge).getByText('30%')).toBeVisible();
    expect(within(gauge).getByText('70%')).toBeVisible();
    const fill = gauge.querySelector('.cm-ev-gauge__fill') as HTMLElement;
    expect(fill.style.transform).toContain('scaleX(');
  });

  it('renders StructuralCommitteeCard, spec sheet, and VSN method on /models and fails open on error', () => {
    hooks.model.mockReturnValue(
      result({
        symbol: 'HG=F',
        trained_at: '2026-12-18T08:00:00Z',
        checkpoint_path: '/models/tft_copper_v5.ckpt',
        config: { hidden_size: 12, max_encoder_length: 15, dropout: 0.3, mrmr_top_k: 5, foundation_prior: { weight: 0.25 }, ensemble_seeds: [42, 137, 256] },
        metrics: { weekly_sample_count: 186, weekly_directional_accuracy: 0.52 },
        variable_importance_method: 'vsn_encoder',
        variable_importance: [
          { feature: 'HG=F_ret5', label: '5D Copper Return', category: 'Momentum', importance: 0.42 },
          { feature: 'macro_fair_value_zscore', label: 'Macro Fair Value', category: 'Macro', importance: 0.28 },
        ],
        quality_gate: { passed: true, reasons: ['All 5D checks passed'], warnings: [], metrics: {} },
      }),
    );
    hooks.longTerm.mockReturnValue(
      result({
        status: 'ok',
        symbol: 'HG=F',
        model_version: 'lt-v5',
        available_horizons: ['20D', '60D'],
        data_window: {
          start_date: '2016-01-01',
          end_date: '2026-12-18',
          weekly_bars: 572,
          years_covered: 11.0,
          fred_macro_enabled: true,
          physical_data_enabled: true,
          cot_positioning_enabled: false,
          symbols_used: ['HG=F'],
        },
        horizons: {
          '20D': {
            components: {
              tabm_weight: 0.4,
              lgbm_weight: 0.3,
              macro_ridge_weight: 0.2,
              theta_weight: 0.1,
              cqr_applied: true,
              consensus_agreement: 0.75,
            },
          },
          '60D': {
            components: {
              tabm_weight: 0.5,
              macro_ridge_weight: 0.3,
              theta_weight: 0.2,
              cqr_applied: false,
            },
          },
        },
        validation: {
          '20D': { quality_gate_passed: true, quality_gate_score: 0.81, non_overlapping_da: 0.58, non_overlapping_sharpe: 0.65, pi80_coverage: 0.79 },
        },
      }),
    );

    render(<ModelsPage />);
    expect(screen.getByText('TFT-ASRO Model')).toHaveClass('cm-display-serif');
    expect(screen.getByText('VSN Encoder')).toBeVisible();
    expect(screen.getByText('60.0%')).toBeVisible();
    expect(screen.getByText('tft_copper_v5.ckpt')).toBeVisible();
    expect(screen.getByText('Long-term committee engine')).toBeVisible();
    expect(screen.getByText('FRED Macro: On')).toBeVisible();
    expect(screen.getByText('LME Physical: On')).toBeVisible();
    expect(screen.getByText('CFTC COT: Off')).toBeVisible();

    cleanup();
    hooks.longTerm.mockReturnValue({ ...result(undefined), isError: true });
    render(<ModelsPage />);
    expect(screen.queryByText('Long-term committee engine')).not.toBeInTheDocument();
    expect(screen.getByText('52.00%')).toBeVisible();
  });

  it('filters validation windows via WindowConsistencyStrip and switches LongTermValidationSection tabs', async () => {
    hooks.validation.mockReturnValue(
      result({
        summary_metrics: { n_windows: 3, total_samples: 150, mean_da: 0.52, mean_sharpe: 0.3, mean_mae: 0.02, mae_vs_naive_zero: 0.96 },
        window_metrics: [
          { window_id: 'W1', directional_accuracy: 0.62, sharpe_ratio: 0.85, mae: 0.018 },
          { window_id: 'W2', directional_accuracy: 0.41, sharpe_ratio: -0.45, mae: 0.025 },
          { window_id: 'W3', directional_accuracy: 0.53, sharpe_ratio: -0.1, mae: 0.021 },
        ],
        theta_comparison: {},
      }),
    );
    hooks.longTerm.mockReturnValue(
      result({
        status: 'ok',
        available_horizons: ['20D', '60D'],
        horizons: {},
        validation: {
          '20D': {
            horizon_key: '20D',
            purge_gap_weeks: 4,
            n_folds: 2,
            n_non_overlapping_samples: 48,
            non_overlapping_da: 0.56,
            non_overlapping_sharpe: 0.42,
            theta_directional_accuracy: 0.49,
            pi80_coverage: 0.78,
            real_hit_40: 0.61,
            tiny_false_hit_rate: 0.14,
            quality_gate_passed: true,
            quality_gate_score: 0.79,
            folds: [
              { fold_index: 1, test_start: '2024-01-01', test_end: '2024-12-31', n_test: 50, n_non_overlapping: 12, non_overlapping_da: 0.58, sharpe_ratio: 0.5, mae_vs_naive_zero: 0.95, mae_vs_theta: 0.97, pi80_coverage: 0.8, brier_score: 0.22 },
            ],
          },
          '60D': {
            horizon_key: '60D',
            purge_gap_weeks: 12,
            n_folds: 1,
            n_non_overlapping_samples: 18,
            non_overlapping_da: 0.63,
            non_overlapping_sharpe: 0.71,
            pi80_coverage: 0.82,
            real_hit_40: 0.67,
            tiny_false_hit_rate: 0.11,
            quality_gate_passed: true,
            quality_gate_score: 0.85,
            folds: [
              { fold_index: 1, test_start: '2023-01-01', test_end: '2025-12-31', n_test: 40, n_non_overlapping: 18, non_overlapping_da: 0.63, sharpe_ratio: 0.71, mae_vs_naive_zero: 0.92, mae_vs_theta: 0.94, pi80_coverage: 0.82, brier_score: 0.2 },
            ],
          },
        },
      }),
    );

    render(<ValidationPage />);
    expect(screen.getByText('Windows: 3')).toBeVisible();
    expect(screen.getByText('Samples: 150')).toBeVisible();
    expect(screen.getByText('DA ≥ 50%: 2/3')).toBeVisible();
    expect(screen.getByText('Sharpe ≥ 0: 1/3')).toBeVisible();

    await userEvent.click(screen.getByRole('button', { name: /DA < 50%/ }));
    expect(screen.getByRole('rowheader', { name: 'W2' })).toBeVisible();
    expect(screen.queryByRole('rowheader', { name: 'W1' })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Sharpe < 0/ }));
    expect(screen.getByRole('rowheader', { name: 'W2' })).toBeVisible();
    expect(screen.getByRole('rowheader', { name: 'W3' })).toBeVisible();

    // Long-term tab switching
    expect(screen.getByText('Purge gap: 4w')).toBeVisible();
    expect(screen.getByText('61.0% / 14.0%')).toBeVisible();
    await userEvent.click(screen.getByRole('tab', { name: /60D/ }));
    expect(screen.getByText('Purge gap: 12w')).toBeVisible();
    expect(screen.getByText('67.0% / 11.0%')).toBeVisible();
  });

  it('renders PipelineFreshnessTimeline SLAs and baseline drift warning on /system', () => {
    hooks.health.mockReturnValue(
      result({
        status: 'degraded',
        db_type: 'postgresql',
        models_found: 2,
        pipeline_locked: false,
        redis_ok: true,
        timestamp: '2026-12-20T12:00:00Z',
        last_snapshot_age_seconds: 3600 * 30,
        last_snapshot_generated_at: '2026-12-19T06:00:00Z',
        last_pipeline_run_at: '2026-12-19T05:55:00Z',
        last_pipeline_status: 'ok',
        last_tft_prediction_at: '2026-12-19T06:00:00Z',
        tft_model_trained_at: '2026-12-14T02:00:00Z',
        tft_reference_price_date: '2026-12-18',
        price_bar_latest_date: '2026-12-19',
        price_bar_staleness_days: 1,
        news_count: 1420,
        price_bars_count: 3500,
      }),
    );

    render(<SystemPage />);
    expect(screen.getByText('Lagging: baseline 2026-12-18 vs latest market close 2026-12-19')).toBeVisible();
    expect(screen.getByText('Legacy snapshot generated')).toBeVisible();
    expect(screen.getByText('1,420')).toBeVisible();
    expect(screen.getByText('3,500')).toBeVisible();
    expect(screen.getByText('SLA OK')).toBeVisible();

    cleanup();
    hooks.health.mockReturnValue(
      result({
        status: 'healthy',
        tft_reference_price_date: '2026-12-19',
        price_bar_latest_date: '2026-12-19',
      }),
    );
    render(<SystemPage />);
    expect(screen.getByText('Aligned · 2026-12-19')).toBeVisible();
  });

  it('uses canonical copper symbol in SystemSkeleton instead of HG.CMX', () => {
    render(<SystemSkeleton />);
    expect(screen.getByText(/Latest PriceBar \(HG=F\)/)).toBeInTheDocument();
    expect(screen.queryByText(/HG\.CMX/)).not.toBeInTheDocument();
  });
});
