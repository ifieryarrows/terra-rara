import type { ReactNode } from 'react';
import '../../design/evidence.css';
import { usePreferences } from '../../contexts/PreferencesContext';
import { PageHeader } from '../ui/PageHeader';
import { SectionHeader } from '../ui/SectionHeader';
import { SkeletonBone } from './SkeletonBone';

export function ModelsSkeleton({ header }: { header?: ReactNode }) {
  const { t } = usePreferences();
  const fallbackHeader = (
    <PageHeader
      eyebrow={t('models.eyebrow')}
      title={t('models.title')}
      description={
        <>
          {t('models.desc')}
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
      aria-label={t('skeleton.loadingModels')}
    >
      <span className="sr-only">{t('skeleton.srModels')}</span>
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
          eyebrow={t('models.primaryEyebrow')}
          title={t('models.primaryTitle')}
          description={t('models.primaryDescShort')}
        />
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            {[
              t('models.weeklyDa'),
              t('models.weeklySharpe'),
              t('models.weeklyPi80'),
              t('models.weeklyMr'),
              t('models.weeklyMae'),
              t('models.weeklySignBalance'),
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
              {[t('models.weeklySortino'), t('models.weeklyTail')].map((label, idx) => (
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
          <span>{t('models.dailySummaryTitle')} <small>{t('models.dailySummaryMeta')}</small></span>
          <span aria-hidden="true">+</span>
        </summary>
        <p className="cm-section-description mb-3">
          {t('models.dailyDescShort')}
        </p>
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-4">
            {[
              t('models.dailyDa'),
              t('models.dailySharpe'),
              t('models.dailySortino'),
              t('models.vr'),
              'MAE',
              'RMSE',
              t('models.dailyTail'),
              t('models.predActualStd'),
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
          title={t('evidence.inputsTitle')}
          description={t('evidence.inputsDesc')}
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
        <summary>{t('models.trainingConfig')}</summary>
      </details>
    </div>
  );
}
