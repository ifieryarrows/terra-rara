import type { ReactNode } from 'react';
import '../../design/evidence.css';
import { PageHeader } from '../ui/PageHeader';
import { SectionHeader } from '../ui/SectionHeader';
import { DEFAULT_COPPER_SYMBOL } from '../../config/instruments';
import { SkeletonBone } from './SkeletonBone';

export function SystemSkeleton({ header }: { header?: ReactNode }) {
  const fallbackHeader = (
    <PageHeader
      eyebrow="04 / AVAILABILITY & FRESHNESS"
      title="System Status"
      description="Infrastructure health, snapshot freshness and queue connectivity."
      actions={
        <>
          <SkeletonBone className="w-20 h-9" rounded="full" />
          <SkeletonBone className="w-24 h-9" rounded="md" />
        </>
      }
    />
  );

  return (
    <div
      className="cm-evidence-page space-y-6 cm-skeleton-view"
      role="status"
      aria-busy="true"
      aria-live="polite"
      aria-label="Loading system status"
    >
      <span className="sr-only">Checking system status. Retrieving service availability and data timestamps.</span>
      {header ?? fallbackHeader}

      {/* Pipeline freshness timeline skeleton */}
      <section className="cm-ev-frame" aria-hidden="true">
        <div className="cm-ev-band-head">
          <SkeletonBone className="w-44 h-5" />
          <SkeletonBone className="w-48 h-3" />
        </div>
        <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-4">
          {[1, 2, 3, 4].map((stage) => (
            <div key={stage} className="cm-ev-stage">
              <SkeletonBone className="w-24 h-3" />
              <SkeletonBone className="w-28 h-4" />
              <SkeletonBone className="w-20 h-3" />
              <SkeletonBone className="w-full h-1.5" rounded="none" />
            </div>
          ))}
        </div>
      </section>

      {/* Health status hairline-split frame */}
      <div className="cm-ev-frame cm-ev-split-50" aria-hidden="true">
        <section className="cm-ev-pane">
          <SectionHeader
            title="Core services"
            description="Availability reported by the health service."
          />
          {[
            'Database',
            'Redis queue',
            'Pipeline lock',
            'Trained models on disk',
          ].map((label, idx) => (
            <div key={idx} className="cm-status-row">
              <span className="text-sm text-[var(--cm-muted)]">{label}</span>
              <div className="flex items-center gap-2">
                <SkeletonBone className="w-2 h-2 rounded-full shrink-0" />
                <SkeletonBone className="w-16 h-4" />
              </div>
            </div>
          ))}
        </section>

        <section className="cm-ev-pane cm-ev-pane--subtle">
          <SectionHeader
            title="Snapshot & data"
            description="Stored observations and the latest available snapshot."
          />
          {[
            'Latest snapshot age',
            'News articles',
            'Price bars',
            'Server timestamp',
          ].map((label, idx) => (
            <div key={idx} className="cm-status-row">
              <span className="text-sm text-[var(--cm-muted)]">{label}</span>
              <div className="flex items-center gap-2">
                <SkeletonBone className="w-2 h-2 rounded-full shrink-0" />
                <SkeletonBone className="w-20 h-4" />
              </div>
            </div>
          ))}
        </section>
      </div>

      {/* Freshness audit ledger skeleton */}
      <section className="cm-ev-frame" aria-hidden="true">
        <div className="cm-ev-pane border-b border-[var(--cm-border)]">
          <SectionHeader
            title="Data freshness"
            description="Compare the worker run, forecast creation and underlying market date separately. A recent run can still use an older market close."
          />
        </div>
        {[
          'Pipeline run (worker) completed',
          'Pipeline status',
          'TFT prediction persisted',
          'TFT baseline close date',
          'TFT model trained',
          `Latest PriceBar (${DEFAULT_COPPER_SYMBOL})`,
          'PriceBar staleness',
        ].map((label, idx) => (
          <div key={idx} className="cm-status-row cm-ev-ledger-row">
            <span className="text-sm text-[var(--cm-muted)]">{label}</span>
            <SkeletonBone className="w-36 h-4" />
            <SkeletonBone className="w-16 h-5" rounded="md" />
          </div>
        ))}
      </section>

      {/* Artifact Storage Section */}
      <section className="cm-ev-frame" aria-hidden="true">
        <div className="cm-ev-pane border-b border-[var(--cm-border)]">
          <SectionHeader title="Model artifact storage" />
        </div>
        <div className="cm-ev-split-50">
          <article className="cm-ev-boundary-cell">
            <p className="text-xs text-[var(--cm-muted)] leading-relaxed m-0">
              HF Hub is used <span className="text-[var(--cm-text)]">only as a model artifact
              store</span> — the weekly training workflow uploads the TFT checkpoint
              there, and the worker downloads it back on cold start. The daily pipeline
              does <span className="text-[var(--cm-text)]">not</span> write predictions or logs
              to HF; all prediction state lives in this database.
            </p>
          </article>
          <div className="cm-ev-boundary-cell space-y-2">
            <SkeletonBone className="w-36 h-4" />
            <SkeletonBone className="w-full h-3" />
            <SkeletonBone className="w-3/4 h-3" />
          </div>
        </div>
      </section>
    </div>
  );
}
