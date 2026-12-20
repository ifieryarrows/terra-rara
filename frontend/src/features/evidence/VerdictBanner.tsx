import type { ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, Info, XCircle } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import type { EvidenceTone } from './evidence-format';

export interface VerdictBannerMetaItem {
  label: string;
  value: ReactNode;
}

export interface VerdictBannerProps {
  tone: EvidenceTone;
  badge: string;
  title: string;
  subtitle?: ReactNode;
  meta?: VerdictBannerMetaItem[];
  reasons?: string[];
  warnings?: string[];
  reasonsLabel?: string;
  warningsLabel?: string;
}

export function VerdictBanner({
  tone,
  badge,
  title,
  subtitle,
  meta,
  reasons,
  warnings,
  reasonsLabel,
  warningsLabel,
}: VerdictBannerProps) {
  const { t } = usePreferences();
  const resolvedReasonsLabel = reasonsLabel ?? t('evidence.gateNotes');
  const resolvedWarningsLabel = warningsLabel ?? t('evidence.stabilityWarnings');
  const Icon =
    tone === 'good'
      ? CheckCircle2
      : tone === 'bad'
        ? XCircle
        : tone === 'warn' || tone === 'copper'
          ? AlertTriangle
          : Info;

  const pillTone =
    tone === 'good'
      ? 'cm-ev-pill--good'
      : tone === 'bad'
        ? 'cm-ev-pill--bad'
        : tone === 'warn' || tone === 'copper'
          ? 'cm-ev-pill--warn'
          : tone === 'forecast'
            ? 'cm-ev-pill--forecast'
            : '';

  const iconTone =
    tone === 'good'
      ? 'cm-tone-good'
      : tone === 'bad'
        ? 'cm-tone-bad'
        : tone === 'warn' || tone === 'copper'
          ? 'cm-tone-copper'
          : tone === 'forecast'
            ? 'cm-tone-forecast'
            : 'text-[var(--cm-muted)]';

  const bannerTone =
    tone === 'good' || tone === 'bad' || tone === 'warn' || tone === 'forecast'
      ? `cm-ev-banner--${tone}`
      : tone === 'copper'
        ? 'cm-ev-banner--warn'
        : '';

  return (
    <div className={`cm-ev-banner ${bannerTone}`}>
      <div className="cm-ev-banner__head">
        <div className="cm-ev-banner__title">
          <Icon size={16} className={iconTone} aria-hidden="true" />
          <span>{title}</span>
        </div>
        <span className={`cm-ev-pill ${pillTone}`}>{badge}</span>
      </div>

      {subtitle && <p className="text-xs leading-relaxed text-[var(--cm-muted)] m-0">{subtitle}</p>}

      {meta && meta.length > 0 && (
        <div className="cm-ev-banner__meta cm-tabular">
          {meta.map((item) => (
            <span key={item.label}>
              <span className="uppercase tracking-wider mr-1.5">{item.label}:</span>
              <strong className="font-medium text-[var(--cm-text)]">{item.value}</strong>
            </span>
          ))}
        </div>
      )}

      {reasons && reasons.length > 0 && (
        <div>
          <p className={`cm-ev-callout-label ${tone === 'good' ? 'cm-tone-good' : 'cm-tone-bad'}`}>
            {resolvedReasonsLabel}
          </p>
          <ul className="cm-ev-banner__list list-disc">
            {reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        </div>
      )}

      {warnings && warnings.length > 0 && (
        <div>
          <p className="cm-ev-callout-label cm-tone-copper">{resolvedWarningsLabel}</p>
          <ul className="cm-ev-banner__list list-disc">
            {warnings.map((warning, idx) => (
              <li key={idx}>{warning}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
