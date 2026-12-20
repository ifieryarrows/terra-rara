import { RefreshCw } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';

export function RefreshButton({ onClick, busy, label }: { onClick: () => void; busy: boolean; label?: string }) {
  const { t } = usePreferences();
  return (
    <button type="button" className="cm-button cm-button--secondary cm-refresh" onClick={onClick} disabled={busy}>
      <RefreshCw size={15} aria-hidden="true" />
      {busy ? t('common.refreshing') : (label ?? t('common.refresh'))}
    </button>
  );
}
