import type { ReactNode } from 'react';
import '../../design/evidence.css';
import { usePreferences } from '../../contexts/PreferencesContext';
import { PageHeader } from '../ui/PageHeader';
import { SectionHeader } from '../ui/SectionHeader';
import { DEFAULT_COPPER_SYMBOL } from '../../config/instruments';
import { SkeletonBone } from './SkeletonBone';

export function SystemSkeleton({ header }: { header?: ReactNode }) {
  const { t } = usePreferences();
  const fallbackHeader = (
    <PageHeader
      eyebrow={t('system.eyebrow')}
      title={t('system.title')}
      description={t('system.desc')}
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
      aria-label={t('skeleton.loadingSystem')}
    >
      <span className="sr-only">{t('skeleton.srSystem')}</span>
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
            title={t('system.coreTitle')}
            description={t('system.coreDesc')}
          />
          {[
            t('system.rowDb'),
            t('system.rowRedis'),
            t('system.rowLock'),
            t('system.rowModels'),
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
            title={t('system.snapTitle')}
            description={t('system.snapDesc')}
          />
          {[
            t('system.rowSnapAge'),
            t('system.rowNewsCount'),
            t('system.rowPriceBars'),
            t('system.rowServerTime'),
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
            title={t('system.ledgerTitle')}
            description={t('system.ledgerDesc')}
          />
        </div>
        {[
          t('system.ledPipeline'),
          t('system.ledPipelineStatus'),
          t('system.ledTftPred'),
          t('system.ledTftBase'),
          t('system.ledTftTrained'),
          t('system.ledPriceBar', { symbol: DEFAULT_COPPER_SYMBOL }),
          t('system.ledStaleness'),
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
          <SectionHeader title={t('system.storageTitle')} />
        </div>
        <div className="cm-ev-split-50">
          <article className="cm-ev-boundary-cell">
            <p className="text-xs text-[var(--cm-muted)] leading-relaxed m-0">
              {t('system.hfBodyPre')}
              <span className="text-[var(--cm-text)]">{t('system.hfBodyStrong1')}</span>
              {t('system.hfBodyMid')}
              <span className="text-[var(--cm-text)]">{t('system.hfBodyStrong2')}</span>
              {t('system.hfBodyPost')}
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
