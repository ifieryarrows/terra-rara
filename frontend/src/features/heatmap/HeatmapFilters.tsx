import { memo, useEffect, useMemo, useState } from 'react';
import type { HeatmapMeta } from './heatmap-layout';
import { FilterChip } from '../../components/ui/FilterChip';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeHeatmapGroup } from '../../i18n/domain';
import type { MarketSessionInfo } from './heatmap-utils';

interface Props {
  groupFilter: string;
  setGroupFilter: (value: string) => void;
  sortFilter: 'Weight' | 'Performance';
  setSortFilter: (value: 'Weight' | 'Performance') => void;
  view: 'market' | 'themes';
  setView: (value: 'market' | 'themes') => void;
  availableGroups: string[];
  meta: HeatmapMeta;
  hasSnapshot: boolean;
  sessionInfo?: MarketSessionInfo;
}

const HeatmapFilters = memo(function HeatmapFilters({
  groupFilter,
  setGroupFilter,
  sortFilter,
  setSortFilter,
  view,
  setView,
  availableGroups,
  meta,
  hasSnapshot,
  sessionInfo,
}: Props) {
  const { readyLocale, t, fmt } = usePreferences();
  const [countdown, setCountdown] = useState(0);
  const [groupQuery, setGroupQuery] = useState('');
  useEffect(() => {
    const tick = () => setCountdown(meta.next_refresh_at
      ? Math.max(0, Math.floor((new Date(meta.next_refresh_at).getTime() - Date.now()) / 1000))
      : 0);
    tick();
    const timer = window.setInterval(tick, 1_000);
    return () => window.clearInterval(timer);
  }, [meta.next_refresh_at]);
  const visibleGroups = useMemo(() => {
    const q = fmt.lower(groupQuery.trim());
    if (!q) return availableGroups;
    return availableGroups.filter((group) => {
      const display = localizeHeatmapGroup(group, readyLocale, t);
      return fmt.lower(display).includes(q) || fmt.lower(group).includes(q);
    });
  }, [availableGroups, fmt, groupQuery, readyLocale, t]);
  const format = (seconds: number) => `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${(seconds % 60).toString().padStart(2, '0')}`;
  const status = !hasSnapshot
    ? meta.refresh_in_progress ? t('heatmap.preparing') : t('heatmap.unavailable')
    : meta.refresh_in_progress ? t('heatmap.refreshing') : meta.is_stale ? t('heatmap.older') : t('heatmap.available');
  const snapshotState = !hasSnapshot ? 'unavailable' : meta.is_stale ? 'stale' : meta.refresh_in_progress ? 'refreshing' : 'available';

  return <div className="cm-heatmap-filters">
    <fieldset className="cm-heatmap-filter-group">
      <legend>{t('heatmap.view')}</legend>
      <div className="cm-heatmap-view-options" role="group" aria-label={t('heatmap.mapViewAria')}>
        <FilterChip onClick={() => setView('market')} active={view === 'market'}>{t('heatmap.market')}</FilterChip>
        <FilterChip onClick={() => setView('themes')} active={view === 'themes'}>{t('heatmap.themes')}</FilterChip>
      </div>
    </fieldset>

    <fieldset className="cm-heatmap-filter-group cm-heatmap-universe">
      <legend>{t('heatmap.universe')}</legend>
      {availableGroups.length > 8 && (
        <input
          type="search"
          className="cm-heatmap-group-search"
          value={groupQuery}
          onChange={(event) => setGroupQuery(event.target.value)}
          placeholder={t('heatmap.filterCategories')}
          aria-label={t('heatmap.filterCategories')}
        />
      )}
      <div className="cm-heatmap-group-list" role="group" aria-label={t('heatmap.filterTopLevel')}>
        <button type="button" className="cm-heatmap-filter-row" aria-pressed={groupFilter === 'ALL'} onClick={() => setGroupFilter('ALL')}>{t('heatmap.allCategories')}</button>
        {visibleGroups.map((group) => (
          <button key={group} type="button" className="cm-heatmap-filter-row" aria-pressed={groupFilter === group} onClick={() => setGroupFilter(group)}>
            {localizeHeatmapGroup(group, readyLocale, t)}
          </button>
        ))}
        {!availableGroups.length && <span className="cm-heatmap-filter-empty">{t('heatmap.categoriesPending')}</span>}
      </div>
    </fieldset>

    <fieldset className="cm-heatmap-filter-group">
      <legend>{t('heatmap.tileSize')}</legend>
      <div className="cm-heatmap-size-options" role="group" aria-label={t('heatmap.cellSizingAria')}>
        <FilterChip onClick={() => setSortFilter('Weight')} active={sortFilter === 'Weight'}>{t('heatmap.weight')}</FilterChip>
        <FilterChip onClick={() => setSortFilter('Performance')} active={sortFilter === 'Performance'}>{t('heatmap.change')}</FilterChip>
      </div>
    </fieldset>

    <div className="cm-heatmap-snapshot" aria-label={t('heatmap.snapshotStatusAria')}>
      <span className={`cm-heatmap-snapshot-dot is-${snapshotState}`} aria-hidden="true"/>
      <div><strong>{status}</strong><span>{meta.next_refresh_at ? `${t('heatmap.nextCheck')} ${format(countdown)}` : t('heatmap.timingUnavailable')}</span></div>
      {meta.source_delay_minutes > 0 && <small>{t('heatmap.delayed')} {t('heatmap.minUnit', { n: meta.source_delay_minutes })}</small>}
      {sessionInfo && <small data-hm-session={sessionInfo.session}>{t(`heatmap.session.${sessionInfo.session}`)}</small>}
    </div>
  </div>;
});

export default HeatmapFilters;
