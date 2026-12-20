import type { ReactNode } from 'react';
import '../../design/evidence.css';
import { PageHeader } from '../ui/PageHeader';
import { SectionHeader } from '../ui/SectionHeader';
import { SkeletonBone } from './SkeletonBone';

export function ModelsSkeleton({ header }: { header?: ReactNode }) {
  const fallbackHeader = (
    <PageHeader
      eyebrow="02 / MODEL INTELLIGENCE"
      title="TFT-ASRO Model"
      description={
        <>
          Weekly strategy, daily diagnostics and the evidence behind each forecast.
          <span className="block mt-1">
            <SkeletonBone className="w-64 h-3.5 inline-block" />
          </span>
        </>
      }
      actions={<SkeletonBone className="w-36 h-9" rounded="md" />}
    />
  );

  return (
    <div
      className="cm-evidence-page space-y-6 cm-skeleton-view"
      role="status"
      aria-busy="true"
      aria-live="polite"
      aria-label="Loading model intelligence"
    >
      <span className="sr-only">Retrieving the available checkpoint and validation metrics.</span>
      {header ?? fallbackHeader}

      {/* Model Card intro & Checkpoint Spec Sheet placeholder */}
      <div className="cm-ev-frame" aria-hidden="true">
        <div className="cm-ev-split-75">
          <div className="cm-ev-pane space-y-3">
            <SkeletonBone className="w-24 h-3" />
            <SkeletonBone className="w-72 h-6" />
            <SkeletonBone className="w-full h-3.5" />
            <SkeletonBone className="w-5/6 h-3.5" />
            <div className="pt-3 space-y-2 border-t border-[var(--cm-border)]">
              <SkeletonBone className="w-40 h-4" rounded="md" />
              <SkeletonBone className="w-3/4 h-3" />
            </div>
          </div>
          <div className="cm-ev-pane cm-ev-pane--subtle space-y-3">
            <SkeletonBone className="w-40 h-3" />
            {[1, 2, 3, 4, 5].map((i) => (
              <div key={i} className="flex justify-between gap-4 py-1.5 border-b border-[var(--cm-border-subtle)] last:border-b-0">
                <SkeletonBone className="w-24 h-3.5" />
                <SkeletonBone className="w-20 h-3.5" />
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Primary Horizon (5D) Blocking Gate Cards + Secondary Stability Strip (8 cards) */}
      <section>
        <SectionHeader
          eyebrow="PRIMARY / 5 TRADING DAYS"
          title="Weekly strategy"
          description="Read the five-day cumulative forecast first. Weekly risk ratios use √52 annualization."
        />
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            {[
              'Weekly Directional Accuracy',
              'Weekly Sharpe Ratio',
              'Weekly PI80 Coverage',
              'Weekly Magnitude Ratio',
              'Weekly MAE vs Naive',
              'Weekly Sign Balance',
            ].map((label, idx) => (
              <div key={idx} className="cm-metric">
                <p className="cm-metric-label">{label}</p>
                <p className="cm-metric-value">
                  <SkeletonBone className="w-24 h-7" rounded="md" />
                </p>
                <SkeletonBone className="w-full h-1.5" rounded="none" />
                <p className="cm-metric-hint">
                  <SkeletonBone className="w-32 h-3" />
                </p>
              </div>
            ))}
          </div>
          <div className="cm-ev-band">
            <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-2">
              {['Weekly Sortino Ratio', 'Weekly Tail Capture'].map((label, idx) => (
                <div key={idx} className="cm-metric">
                  <p className="cm-metric-label">{label}</p>
                  <p className="cm-metric-value">
                    <SkeletonBone className="w-20 h-7" rounded="md" />
                  </p>
                  <p className="cm-metric-hint">
                    <SkeletonBone className="w-28 h-3" />
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Single-Step Diagnostics (T+1) — closed by default to avoid CLS */}
      <details className="cm-data-disclosure cm-diagnostics">
        <summary>
          <span>Daily diagnostics <small>T+1 · single-step evidence</small></span>
          <span aria-hidden="true">+</span>
        </summary>
        <p className="cm-section-description mb-3">
          These metrics describe the daily path. Daily risk ratios use √252 annualization; evaluate them separately from the weekly strategy above.
        </p>
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-4">
            {[
              'Daily Directional Accuracy',
              'Daily Sharpe Ratio',
              'Daily Sortino Ratio',
              'Variance Ratio',
              'MAE',
              'RMSE',
              'Daily Tail Capture',
              'Pred σ / Actual σ',
            ].map((label, idx) => (
              <div key={idx} className="cm-metric">
                <p className="cm-metric-label">{label}</p>
                <p className="cm-metric-value">
                  <SkeletonBone className="w-20 h-7" rounded="md" />
                </p>
                <p className="cm-metric-hint">
                  <SkeletonBone className="w-28 h-3" />
                </p>
              </div>
            ))}
          </div>
        </div>
      </details>

      {/* Feature Importance Placeholder */}
      <section>
        <SectionHeader
          title="Model inputs"
          description="Relative feature importance from the published model. Importance describes model use, not a causal effect on price."
        />
        <div className="cm-ev-frame" aria-hidden="true">
          {[95, 78, 62, 45, 30].map((pct, idx) => (
            <div key={idx} className="cm-ev-input-row space-y-2">
              <div className="flex justify-between items-center text-sm">
                <div className="flex items-center gap-2">
                  <SkeletonBone className="w-16 h-4" rounded="md" />
                  <SkeletonBone className="w-36 h-4" />
                </div>
                <SkeletonBone className="w-12 h-3.5" />
              </div>
              <div className="cm-ev-bar-track">
                <SkeletonBone className="h-full" style={{ width: `${pct}%` }} rounded="none" />
              </div>
            </div>
          ))}
        </div>
      </section>

      <details className="cm-data-disclosure">
        <summary>Training configuration</summary>
      </details>
    </div>
  );
}
