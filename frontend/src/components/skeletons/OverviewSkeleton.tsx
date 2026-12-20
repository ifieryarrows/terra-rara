import { Globe } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { SkeletonBone } from './SkeletonBone';

// Map skeleton shared between OverviewSkeleton and OverviewPage
export const MapSkeleton = () => {
  const { t } = usePreferences();
  return (
    <div className="cm-map-skeleton w-full flex items-center justify-center" aria-hidden="true">
      <div className="flex flex-col items-center gap-3">
        <div className="cm-map-skeleton__visual" aria-hidden="true">
          <span className="cm-map-skeleton__orbit" />
          <span className="cm-map-skeleton__orbit cm-map-skeleton__orbit--reverse" />
          <Globe size={32} className="cm-map-skeleton__globe" />
        </div>
        <span className="text-slate-400 text-xs">{t('skeleton.loadingMap')}</span>
      </div>
    </div>
  );
};

export function OverviewSkeleton() {
  const { t } = usePreferences();
  return (
    <div
      className="cm-market-dashboard cm-desk-v2 cm-skeleton-view"
      data-cm-dashboard-ready="false"
      role="status"
      aria-busy="true"
      aria-live="polite"
      aria-label={t('skeleton.loadingOverview')}
    >
      <span className="sr-only">{t('skeleton.srOverview')}</span>

      {/* Exact 2-row v2 entity header skeleton */}
      <header className="cm-entity-header" aria-hidden="true">
        <div className="cm-entity-row-1">
          <div className="cm-entity-identity">
            <div className="cm-entity-title-group">
              <span className="cm-entity-title cm-display-serif">{t('header.entityTitle')}</span>
              <span className="cm-entity-ticker">HG=F · USD/lb</span>
            </div>
            <div className="cm-entity-spot">
              <SkeletonBone className="h-5 w-20" rounded="md" />
              <SkeletonBone className="h-4 w-14" rounded="md" />
              <SkeletonBone className="h-4 w-12" rounded="full" />
            </div>
          </div>

          <SkeletonBone className="h-8 w-full max-w-[22rem]" rounded="md" />

          <div className="cm-entity-summary-actions">
            <SkeletonBone className="h-6 w-36 hidden sm:block" rounded="md" />
            <SkeletonBone className="h-7 w-20" rounded="md" />
            <SkeletonBone className="h-7 w-7" rounded="md" />
          </div>
        </div>

        <div className="cm-entity-row-2">
          <div className="cm-entity-tabs">
            {[72, 136, 114, 88].map((w, idx) => (
              <SkeletonBone key={idx} className="h-5" rounded="md" width={`${w}px`} />
            ))}
          </div>
          <SkeletonBone className="h-3.5 w-28 hidden sm:block" rounded="md" />
        </div>
      </header>

      {/* Active 5D Desk 66% / 34% layout skeleton */}
      <div className="cm-desk-grid" aria-hidden="true">
        {/* Left ~66%: Borderless Chart Canvas + Hairline + Research Brief */}
        <div className="cm-desk-canvas">
          <div id="price-forecast" className="cm-desk-chart-canvas space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <SkeletonBone className="h-6 w-28" rounded="md" />
                <SkeletonBone className="h-6 w-20" rounded="md" />
              </div>
              <SkeletonBone className="h-6 w-44" rounded="md" />
            </div>
            <SkeletonBone className="h-7 w-full" rounded="md" />
            <div className="cm-price-plot cm-chart-skeleton-plot rounded-lg" />
          </div>

          <hr className="cm-hairline-rule" />

          <section id="research-brief" className="cm-brief-canvas space-y-3">
            <div className="flex items-center justify-between gap-3">
              <div className="space-y-1.5">
                <SkeletonBone className="h-2.5 w-36" rounded="md" />
                <SkeletonBone className="h-5 w-52" rounded="md" />
              </div>
              <SkeletonBone className="h-5 w-20" rounded="full" />
            </div>
            <SkeletonBone className="h-10 w-full" rounded="md" />
            <div className="space-y-2">
              <SkeletonBone className="h-3.5 w-full" rounded="md" />
              <SkeletonBone className="h-3.5 w-5/6" rounded="md" />
            </div>
            <div className="flex flex-wrap gap-2 pt-1">
              <SkeletonBone className="h-7 w-32" rounded="full" />
              <SkeletonBone className="h-7 w-28" rounded="full" />
              <SkeletonBone className="h-7 w-28" rounded="full" />
            </div>
          </section>
        </div>

        {/* Right ~34%: Single Elevated Bordered Decision Ticket */}
        <aside className="cm-tactical-rail">
          <section id="weekly-outlook" className="cm-ticket-surface cm-ticket-stack">
            <div className="cm-ticket-surface__head">
              <SkeletonBone className="h-3 w-36" rounded="md" />
              <SkeletonBone className="h-3 w-20" rounded="md" />
            </div>

            <div className="space-y-2.5">
              <SkeletonBone className="h-7 w-44" rounded="md" />
              <SkeletonBone className="h-4 w-36" rounded="md" />
            </div>

            <div className="cm-ticket-section space-y-2">
              <div className="flex justify-between">
                <SkeletonBone className="h-3 w-24" rounded="md" />
                <SkeletonBone className="h-3 w-20" rounded="md" />
              </div>
              <SkeletonBone className="h-7 w-full" rounded="md" />
            </div>

            <div className="cm-ticket-section space-y-3">
              <div className="flex justify-between">
                <SkeletonBone className="h-3.5 w-32" rounded="md" />
                <SkeletonBone className="h-3.5 w-28" rounded="md" />
              </div>
              <SkeletonBone className="h-3 w-full" rounded="full" />
              <div className="grid grid-cols-3 gap-2 pt-1">
                <SkeletonBone className="h-10 w-full" rounded="md" />
                <SkeletonBone className="h-10 w-full" rounded="md" />
                <SkeletonBone className="h-10 w-full" rounded="md" />
              </div>
            </div>

            <div className="cm-ticket-section space-y-2">
              <SkeletonBone className="h-4 w-48" rounded="md" />
              <SkeletonBone className="h-3.5 w-full" rounded="md" />
            </div>

            <div id="model-reliability" className="cm-ticket-health space-y-2.5">
              <div className="flex justify-between items-center">
                <SkeletonBone className="h-4 w-32" rounded="md" />
                <SkeletonBone className="h-3 w-24" rounded="md" />
              </div>
              <div className="grid grid-cols-3 gap-2">
                <SkeletonBone className="h-8 w-full" rounded="md" />
                <SkeletonBone className="h-8 w-full" rounded="md" />
                <SkeletonBone className="h-8 w-full" rounded="md" />
              </div>
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
