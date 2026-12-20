import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.tsx';
import { detectInitialLocale } from './contexts/PreferencesContext';
import { loadLocale } from './i18n/translations';
import './App.css';

function renderApp() {
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}

const initialLocale = detectInitialLocale();
if (initialLocale === 'tr') {
  void loadLocale('tr').finally(renderApp);
} else {
  renderApp();
}
