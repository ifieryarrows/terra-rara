import { Link } from 'react-router-dom';
import { usePreferences } from '../../contexts/PreferencesContext';
import { BrandMark } from './BrandMark';

export function Brand() {
  const { t } = usePreferences();
  return (
    <Link to="/" className="cm-brand" aria-label={t('nav.brandHomeAria')}>
      <BrandMark size={38} variant="primary" className="cm-brand-mark" />
      <span className="cm-brand-wordmark" aria-hidden="true">
        <span className="cm-brand-name">COPPERMIND</span>
        <span className="cm-brand-sub">TERRA RARA</span>
      </span>
    </Link>
  );
}
