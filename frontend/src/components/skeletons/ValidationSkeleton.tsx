import type { ReactNode } from 'react';
import '../../design/evidence.css';
import { usePreferences } from '../../contexts/PreferencesContext';
import { PageHeader } from '../ui/PageHeader';
import { SectionHeader } from '../ui/SectionHeader';
import { SkeletonBone } from './SkeletonBone';

export function ValidationSkeleton({ header }: { header?: ReactNode }) {
  const { t } = usePreferences();
  const fallbackHeader = (
    <PageHeader
      eyebrow={t('validation.eyebrow')}
      title={t('validation.title')}
      description={
        <>
          {t('validation.desc')}
          <span className="block mt-1">
            <SkeletonBone className="w-56 h-3.5 inline-block" />
          </span>
        </>
      }
      actions={
        <>
          <SkeletonBone className="w-24 h-9" rounded="full" />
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
      aria-label={t('skeleton.loadingValidation')}
    >
      <span className="sr-only">{t('skeleton.srValidation')}</span>
      {header ?? fallbackHeader}

      {/* Provenance strip */}
      <div className="cm-ev-provenance" aria-hidden="true">
        <span className="cm-ev-provenance__item"><SkeletonBone className="w-20 h-4" /></span>
        <span className="cm-ev-provenance__item"><SkeletonBone className="w-24 h-4" /></span>
        <span className="cm-ev-provenance__item"><SkeletonBone className="w-36 h-4" /></span>
      </div>

      {/* Out of Sample Backtest Summary Metrics */}
      <section>
        <SectionHeader
          eyebrow={t('validation.glanceEyebrow')}
          title={t('validation.glanceTitle')}
          description={t('validation.glanceDesc')}
        />
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-metric-grid cm-ev-hairline-grid cm-ev-hairline-grid--cols-3">
            {[
              { label: t('validation.da'), hasGauge: true },
              { label: t('validation.sharpe'), hasGauge: true },
              { label: t('validation.vr'), hasGauge: true },
              { label: 'MAE', hasGauge: false },
              { label: 'RMSE', hasGauge: false },
            ].map((item, idx) => (
              <div key={idx} className="cm-metric">
                <p className="cm-metric-label">{item.label}</p>
                <p className="cm-metric-value">
                  <SkeletonBone className="w-24 h-7" rounded="md" />
                </p>
                {item.hasGauge ? (
                  <SkeletonBone className="w-full h-1.5" rounded="none" />
                ) : (
                  <p className="cm-metric-hint">
                    <SkeletonBone className="w-32 h-3" />
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Against the Theta baseline */}
      <section>
        <SectionHeader
          title={t('report.titleTheta')}
          description={t('report.descTheta')}
        />
        <div className="cm-ev-frame cm-ev-split-compare" aria-hidden="true">
          <div className="cm-table-scroll">
            <table className="cm-table">
              <caption>{t('report.captionShort')}</caption>
              <thead>
                <tr>
                  <th scope="col">{t('report.colMetric')}</th>
                  <th scope="col">TFT-ASRO</th>
                  <th scope="col">Theta</th>
                  <th scope="col">{t('report.colGuide')}</th>
                </tr>
              </thead>
              <tbody>
                {[t('validation.colDa'), t('validation.colSharpe'), 'MAE'].map((label, idx) => (
                  <tr key={idx}>
                    <th scope="row">{label}</th>
                    <td><SkeletonBone className="w-16 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-16 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-24 h-3" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="cm-ev-pane cm-ev-pane--subtle space-y-3">
            <SkeletonBone className="w-36 h-3" />
            <SkeletonBone className="w-full h-1.5" rounded="none" />
            <SkeletonBone className="w-4/5 h-1.5" rounded="none" />
            <SkeletonBone className="w-full h-1.5" rounded="none" />
            <SkeletonBone className="w-3/5 h-1.5" rounded="none" />
          </div>
        </div>
        <details className="cm-data-disclosure mt-4" aria-hidden="true">
          <summary tabIndex={-1}>{t('report.details')}</summary>
        </details>
      </section>

      {/* Window consistency strip & slice table skeleton */}
      <section>
        <SectionHeader
          title={t('validation.windowTitleBase')}
          description={t('validation.windowDesc')}
        />
        <div className="cm-ev-frame" aria-hidden="true">
          <div className="cm-ev-band-head">
            <div className="flex gap-1.5">
              <SkeletonBone className="w-24 h-6" rounded="md" />
              <SkeletonBone className="w-24 h-6" rounded="md" />
            </div>
            <div className="flex gap-1.5">
              <SkeletonBone className="w-16 h-7" rounded="md" />
              <SkeletonBone className="w-20 h-7" rounded="md" />
            </div>
          </div>
          <div className="cm-ev-strip__chart">
            <SkeletonBone className="w-full h-14" rounded="none" />
          </div>
          <div className="cm-table-scroll">
            <table className="cm-table">
              <caption>{t('validation.windowCaptionShort')}</caption>
              <thead>
                <tr>
                  <th scope="col">{t('validation.colWindow')}</th>
                  <th scope="col">{t('validation.colDa')}</th>
                  <th scope="col">{t('validation.colSharpe')}</th>
                  <th scope="col">MAE</th>
                  <th scope="col">RMSE</th>
                  <th scope="col">{t('validation.colVr')}</th>
                </tr>
              </thead>
              <tbody>
                {[1, 2, 3, 4, 5].map((windowNum) => (
                  <tr key={windowNum}>
                    <th scope="row">{windowNum}</th>
                    <td><SkeletonBone className="w-16 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-14 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-16 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-16 h-4 ml-auto" /></td>
                    <td><SkeletonBone className="w-14 h-4 ml-auto" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
