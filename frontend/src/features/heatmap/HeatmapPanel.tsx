import React, {
  Profiler,
  forwardRef,
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import HeatmapFilters from './HeatmapFilters';
import HeatmapTreemap, { type CategoryAnchor } from './HeatmapTreemap';
import HeatmapCategoryPanel, { type HeatmapCategoryPanelHandle } from './HeatmapCategoryPanel';
import {
  aggregateTinyLeaves,
  compressLeafWeights,
  type HeatmapData,
  type HeatmapMeta,
  type HeatmapNode,
} from './heatmap-layout';
import { recordCommit, recordLongTask } from './performance';
import { getMarketSessionState, type MarketSessionInfo } from './heatmap-utils';
import { useMarketHeatmap } from '../../hooks/useQueries';
import { ViewState } from '../../components/ui/ViewState';
import { RefreshButton } from '../../components/ui/RefreshButton';
import { Maximize2, Minimize2, PanelLeftClose, PanelLeftOpen } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { localizeHeatmapGroup } from '../../i18n/domain';
import './heatmap.css';

const useIsomorphicLayoutEffect = typeof window !== 'undefined' ? useLayoutEffect : useEffect;

const OPEN_DELAY_MS = 90;
const CLOSE_DELAY_MS = 180;
const RESIZE_THRESHOLD_PX = 4;

function transformTree(
  raw: HeatmapNode,
  groupFilter: string,
  sortFilter: 'Weight' | 'Performance',
): HeatmapNode {
  const transform = (node: HeatmapNode | HeatmapData): HeatmapNode | HeatmapData => {
    if ('children' in node && node.children) {
      return { ...node, children: node.children.map(transform) } as HeatmapNode;
    }
    const leaf = node as HeatmapData;
    return sortFilter === 'Performance'
      ? { ...leaf, weight: Math.max(0.01, Math.abs(leaf.changePercent || 0.01)) * 1_000, weightLabel: 'Performance' }
      : { ...leaf };
  };
  const transformed = transform(raw) as HeatmapNode;
  if (groupFilter !== 'ALL') {
    transformed.children = (transformed.children || []).filter((group) => group.name === groupFilter);
  }
  return sortFilter === 'Weight' ? compressLeafWeights(transformed, 0.1) : transformed;
}

function findMapCategory(node: HeatmapNode, id: string): HeatmapNode | null {
  if (!node.children?.length) return null;
  if (String(node.id || node.name) === id) return node;
  for (const child of node.children) {
    if (!('children' in child) || !child.children?.length) continue;
    const match = findMapCategory(child as HeatmapNode, id);
    if (match) return match;
  }
  return null;
}

function indexCategoryLeaves(root: HeatmapNode): Map<string, HeatmapData[]> {
  const index = new Map<string, HeatmapData[]>();
  const visit = (node: HeatmapNode | HeatmapData, depth: number): HeatmapData[] => {
    const children = 'children' in node ? node.children : undefined;
    if (!children?.length) return [node as HeatmapData];
    const leaves = children.flatMap((child) => visit(child, depth + 1));
    const category = node as HeatmapNode;
    index.set(String(category.id || `${depth}-${category.name}`), leaves);
    if (category.id) index.set(String(category.id), leaves);
    if (!index.has(category.name)) index.set(category.name, leaves);
    return leaves;
  };
  visit(root, 0);
  return index;
}

interface HeatmapFocusEntry {
  id: string;
  name: string;
}

export type HeatmapPopoverMode = 'idle' | 'hovered' | 'pinned';

export interface HeatmapPopoverState {
  mode: HeatmapPopoverMode;
  anchor: CategoryAnchor | null;
  leaf: HeatmapData | null;
}

export type HeatmapPopoverEvent =
  | { type: 'hover-open'; anchor: CategoryAnchor }
  | { type: 'hover-close' }
  | { type: 'leaf-hover'; leaf: HeatmapData | null }
  | { type: 'click-anchor'; anchor: CategoryAnchor }
  | { type: 'clear' };

export const INITIAL_HEATMAP_POPOVER_STATE: HeatmapPopoverState = {
  mode: 'idle',
  anchor: null,
  leaf: null,
};

export function advanceHeatmapPopover(
  state: HeatmapPopoverState,
  event: HeatmapPopoverEvent,
): HeatmapPopoverState {
  switch (event.type) {
    case 'hover-open':
      if (state.mode === 'pinned') return state;
      return { ...state, mode: 'hovered', anchor: event.anchor };
    case 'hover-close':
      if (state.mode === 'pinned') return state;
      return INITIAL_HEATMAP_POPOVER_STATE;
    case 'leaf-hover':
      if (state.mode === 'pinned') return state;
      return { ...state, leaf: event.leaf };
    case 'click-anchor': {
      if (!event.anchor.isLeafTap && state.mode === 'pinned' && state.anchor?.id === event.anchor.id) {
        return INITIAL_HEATMAP_POPOVER_STATE;
      }
      const nextLeaf = event.anchor.isLeafTap ? (event.anchor.tappedLeaf ?? state.leaf) : null;
      return {
        mode: 'pinned',
        anchor: event.anchor,
        leaf: nextLeaf,
      };
    }
    case 'clear':
      return INITIAL_HEATMAP_POPOVER_STATE;
  }
}

export interface HeatmapPopoverHostHandle {
  handleCategoryHover: (anchor: CategoryAnchor | null) => void;
  moveCategoryPanel: (x: number, y: number) => void;
  handleLeafHover: (leaf: HeatmapData | null) => void;
  handleHoverInvalidated: () => void;
  handleCategoryClick: (anchor: CategoryAnchor) => void;
  clear: () => void;
  dismissActive: () => boolean;
}

interface HeatmapPopoverHostProps {
  categoryLeafIndex: Map<string, HeatmapData[]>;
  sourceTree: HeatmapNode | null;
  renderTree: HeatmapNode | null;
  focusedPath: HeatmapFocusEntry[];
  view: 'market' | 'themes';
  onDrillDown: (anchor: CategoryAnchor) => void;
  onPinnedCategoryChange: (id: string | null) => void;
}

const HeatmapPopoverHost = memo(forwardRef<HeatmapPopoverHostHandle, HeatmapPopoverHostProps>(function HeatmapPopoverHost({
  categoryLeafIndex,
  sourceTree,
  renderTree,
  focusedPath,
  view,
  onDrillDown,
  onPinnedCategoryChange,
}, ref) {
  const [popover, setPopover] = useState<HeatmapPopoverState>(INITIAL_HEATMAP_POPOVER_STATE);
  const hoveredAnchor = popover.mode !== 'idle' ? popover.anchor : null;
  const pinnedAnchor = popover.mode === 'pinned' ? popover.anchor : null;
  const hoveredLeaf = popover.leaf;
  const activeAnchor = pinnedAnchor || hoveredAnchor;

  const openTimer = useRef<number | null>(null);
  const closeTimer = useRef<number | null>(null);
  const leafHoverFrame = useRef<number | null>(null);
  const pendingLeafRef = useRef<HeatmapData | null>(null);
  const latestPointer = useRef<{ x: number; y: number } | null>(null);
  const categoryPanelRef = useRef<HeatmapCategoryPanelHandle>(null);
  const hoverStateRef = useRef({ mode: popover.mode, hoveredAnchor, pinnedAnchor });
  hoverStateRef.current = { mode: popover.mode, hoveredAnchor, pinnedAnchor };

  const pinnedId = pinnedAnchor?.id || null;
  useEffect(() => {
    onPinnedCategoryChange(pinnedId);
  }, [onPinnedCategoryChange, pinnedId]);

  const clearTimer = (timerRef: React.MutableRefObject<number | null>) => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = null;
  };

  const cancelLeafHoverFrame = () => {
    if (leafHoverFrame.current !== null) {
      cancelAnimationFrame(leafHoverFrame.current);
      leafHoverFrame.current = null;
    }
  };

  const cancelClose = useCallback(() => clearTimer(closeTimer), []);

  const scheduleClose = useCallback(() => {
    clearTimer(openTimer);
    clearTimer(closeTimer);
    cancelLeafHoverFrame();
    closeTimer.current = window.setTimeout(() => {
      setPopover((prev) => advanceHeatmapPopover(prev, { type: 'hover-close' }));
    }, CLOSE_DELAY_MS);
  }, []);

  useEffect(() => () => {
    clearTimer(openTimer);
    clearTimer(closeTimer);
    cancelLeafHoverFrame();
  }, []);

  useImperativeHandle(ref, () => ({
    handleCategoryHover(anchor) {
      const { hoveredAnchor: currentHovered, pinnedAnchor: currentPinned } = hoverStateRef.current;
      if (currentPinned) return;
      if (!anchor) {
        scheduleClose();
        return;
      }
      if (anchor.pointer) latestPointer.current = anchor.pointer;
      const pointerDriven = !!anchor.pointer;
      clearTimer(closeTimer);
      clearTimer(openTimer);
      if (currentHovered?.id === anchor.id) return;
      openTimer.current = window.setTimeout(() => {
        const nextAnchor = pointerDriven && latestPointer.current ? { ...anchor, pointer: latestPointer.current } : anchor;
        setPopover((prev) => advanceHeatmapPopover(prev, { type: 'hover-open', anchor: nextAnchor }));
      }, OPEN_DELAY_MS);
    },
    moveCategoryPanel(x, y) {
      latestPointer.current = { x, y };
      if (!hoverStateRef.current.pinnedAnchor) categoryPanelRef.current?.move(x, y);
    },
    handleLeafHover(leaf) {
      if (hoverStateRef.current.pinnedAnchor) return;
      pendingLeafRef.current = leaf;
      if (leafHoverFrame.current === null) {
        leafHoverFrame.current = requestAnimationFrame(() => {
          leafHoverFrame.current = null;
          if (hoverStateRef.current.pinnedAnchor) return;
          const nextLeaf = pendingLeafRef.current;
          setPopover((prev) => advanceHeatmapPopover(prev, { type: 'leaf-hover', leaf: nextLeaf }));
        });
      }
    },
    handleHoverInvalidated() {
      if (hoverStateRef.current.pinnedAnchor) return;
      clearTimer(openTimer);
      clearTimer(closeTimer);
      cancelLeafHoverFrame();
      setPopover((prev) => advanceHeatmapPopover(prev, { type: 'hover-close' }));
    },
    handleCategoryClick(anchor) {
      clearTimer(openTimer);
      clearTimer(closeTimer);
      cancelLeafHoverFrame();
      setPopover((prev) => advanceHeatmapPopover(prev, { type: 'click-anchor', anchor }));
    },
    clear() {
      clearTimer(openTimer);
      clearTimer(closeTimer);
      cancelLeafHoverFrame();
      setPopover((prev) => advanceHeatmapPopover(prev, { type: 'clear' }));
    },
    dismissActive() {
      if (hoverStateRef.current.mode === 'idle') return false;
      clearTimer(openTimer);
      clearTimer(closeTimer);
      cancelLeafHoverFrame();
      setPopover((prev) => advanceHeatmapPopover(prev, { type: 'clear' }));
      return true;
    },
  }), [scheduleClose]);

  const panelLeaves = useMemo(
    () => activeAnchor
      ? categoryLeafIndex.get(activeAnchor.id) || categoryLeafIndex.get(activeAnchor.name) || []
      : [],
    [activeAnchor, categoryLeafIndex],
  );
  const canDrillActiveAnchor = useMemo(
    () => Boolean(
      activeAnchor
      && sourceTree
      && findMapCategory(renderTree || sourceTree, activeAnchor.id)
      && focusedPath[focusedPath.length - 1]?.id !== activeAnchor.id,
    ),
    [activeAnchor, focusedPath, renderTree, sourceTree],
  );

  if (!activeAnchor) return null;

  return (
    <HeatmapCategoryPanel
      ref={categoryPanelRef}
      categoryId={activeAnchor.id}
      categoryName={activeAnchor.name}
      leaves={panelLeaves}
      activeLeaf={hoveredLeaf}
      anchor={activeAnchor}
      view={view}
      pinned={!!pinnedAnchor}
      onPointerEnter={cancelClose}
      onPointerLeave={() => { if (!pinnedAnchor) scheduleClose(); }}
      onDrillDown={canDrillActiveAnchor ? () => onDrillDown(activeAnchor) : undefined}
      onClose={() => setPopover((prev) => advanceHeatmapPopover(prev, { type: 'clear' }))}
    />
  );
}));

export const HeatmapPanel: React.FC = () => {
  const { readyLocale, t } = usePreferences();
  const [view, setView] = useState<'market' | 'themes'>('market');
  const { data: rawData, isError, isLoading, refetch, isFetching } = useMarketHeatmap(view);
  const [groupFilter, setGroupFilter] = useState('ALL');
  const [sortFilter, setSortFilter] = useState<'Weight' | 'Performance'>('Weight');
  const [pinnedCategoryId, setPinnedCategoryId] = useState<string | null>(null);
  const [focusedPath, setFocusedPath] = useState<HeatmapFocusEntry[]>([]);
  const [dimensions, setDimensions] = useState({ width: 0, height: 661 });
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sessionInfo, setSessionInfo] = useState<MarketSessionInfo>(() => getMarketSessionState());

  useEffect(() => {
    const syncSession = () => {
      const next = getMarketSessionState();
      setSessionInfo((prev) => (prev.session === next.session ? prev : next));
    };
    const timer = window.setInterval(syncSession, 30_000);
    return () => window.clearInterval(timer);
  }, []);

  const containerRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLElement>(null);
  const fullscreenButtonRef = useRef<HTMLButtonElement>(null);
  const popoverHostRef = useRef<HeatmapPopoverHostHandle>(null);
  const resizeFrame = useRef<number | null>(null);
  const lastDimensionsRef = useRef({ width: 0, height: 0 });
  // Portal exit mounts a new inline button; resolve the current node at cleanup.
  const restoreFullscreenFocus = useCallback(() => fullscreenButtonRef.current?.focus({ preventScroll: true }), []);

  useEffect(() => {
    if (!isFullscreen) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    fullscreenButtonRef.current?.focus();
    const containFocus = (event: KeyboardEvent) => {
      if (event.key !== 'Tab') return;
      const controls = [...(panelRef.current?.querySelectorAll<HTMLElement>('button:not(:disabled), select, a[href], [tabindex="0"]') ?? [])].filter(node => node.getClientRects().length);
      const first = controls[0];
      const last = controls[controls.length - 1];
      if (!first) { event.preventDefault(); return; }
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    window.addEventListener('keydown', containFocus);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener('keydown', containFocus);
      restoreFullscreenFocus();
    };
  }, [isFullscreen, restoreFullscreenFocus]);

  // Measure initial dimensions synchronously before paint so frame 1 renders
  // the treemap at full size with zero CLS.
  useIsomorphicLayoutEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const bounds = element.getBoundingClientRect();
    const initialWidth = Math.max(0, Math.floor(bounds.width || element.clientWidth));
    const initialHeight = Math.max(0, Math.floor(bounds.height || element.clientHeight));
    if (initialWidth > 0 && initialHeight > 0) {
      lastDimensionsRef.current = { width: initialWidth, height: initialHeight };
      setDimensions((previous) =>
        previous.width === initialWidth && previous.height === initialHeight
          ? previous
          : { width: initialWidth, height: initialHeight },
      );
    }
  }, [isFullscreen]);

  // Throttle ResizeObserver updates via rAF + 4px threshold so minor sub-pixel
  // jitter never triggers expensive aggregateTinyLeaves / layoutTreemap passes.
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    let pending: { width: number; height: number } | null = null;
    const flush = () => {
      resizeFrame.current = null;
      if (!pending) return;
      const nextWidth = Math.max(0, Math.floor(pending.width));
      const nextHeight = Math.max(0, Math.floor(pending.height));
      pending = null;
      if (nextWidth <= 0 || nextHeight <= 0) return;
      const prev = lastDimensionsRef.current;
      const uninitialized = prev.width === 0 || prev.height === 0;
      if (
        !uninitialized
        && Math.abs(nextWidth - prev.width) < RESIZE_THRESHOLD_PX
        && Math.abs(nextHeight - prev.height) < RESIZE_THRESHOLD_PX
      ) {
        return;
      }
      lastDimensionsRef.current = { width: nextWidth, height: nextHeight };
      setDimensions({ width: nextWidth, height: nextHeight });
    };
    const schedule = (width: number, height: number) => {
      pending = { width, height };
      if (resizeFrame.current === null) {
        resizeFrame.current = requestAnimationFrame(flush);
      }
    };
    if (typeof ResizeObserver === 'undefined') {
      const bounds = element.getBoundingClientRect();
      schedule(bounds.width, bounds.height);
      const onResize = () => {
        const next = element.getBoundingClientRect();
        schedule(next.width, next.height);
      };
      window.addEventListener('resize', onResize);
      return () => {
        window.removeEventListener('resize', onResize);
        if (resizeFrame.current !== null) {
          cancelAnimationFrame(resizeFrame.current);
          resizeFrame.current = null;
        }
      };
    }
    const observer = new ResizeObserver(([entry]) => schedule(entry.contentRect.width, entry.contentRect.height));
    observer.observe(element);
    return () => {
      observer.disconnect();
      if (resizeFrame.current !== null) {
        cancelAnimationFrame(resizeFrame.current);
        resizeFrame.current = null;
      }
    };
  }, [isFullscreen]);

  useEffect(() => {
    if (typeof PerformanceObserver === 'undefined') return;
    try {
      const observer = new PerformanceObserver((list) => {
        list.getEntries().forEach((entry) => recordLongTask(entry.duration));
      });
      observer.observe({ entryTypes: ['longtask'] });
      return () => observer.disconnect();
    } catch {
      return undefined;
    }
  }, []);

  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (popoverHostRef.current?.dismissActive()) return;
      if (isFullscreen) setIsFullscreen(false);
    };
    window.addEventListener('keydown', keydown);
    return () => window.removeEventListener('keydown', keydown);
  }, [isFullscreen]);

  useEffect(() => {
    setGroupFilter('ALL');
    popoverHostRef.current?.clear();
    setFocusedPath([]);
  }, [view]);

  useEffect(() => setFocusedPath([]), [groupFilter]);

  const meta = ((rawData as HeatmapNode | undefined)?._meta || {}) as HeatmapMeta;
  const rawChildren = (rawData as HeatmapNode | undefined)?.children;
  const rawId = (rawData as HeatmapNode | undefined)?.id;
  const rawName = (rawData as HeatmapNode | undefined)?.name;
  const hasRawData = Boolean(rawData);
  const sourceTree = useMemo<HeatmapNode | null>(() => {
    if (!hasRawData) return null;
    return transformTree(
      { id: rawId, name: rawName || 'Market', children: rawChildren } as HeatmapNode,
      groupFilter,
      sortFilter,
    );
  }, [groupFilter, hasRawData, rawChildren, rawId, rawName, sortFilter]);
  const focusedTree = useMemo(() => {
    if (!sourceTree) return null;
    let current = sourceTree;
    for (const entry of focusedPath) {
      const next = findMapCategory(current, entry.id);
      if (!next) return null;
      current = next;
    }
    return current;
  }, [focusedPath, sourceTree]);
  const renderTree = useMemo(
    () => focusedTree ? aggregateTinyLeaves(focusedTree, dimensions.width, dimensions.height) : null,
    [dimensions.height, dimensions.width, focusedTree],
  );
  const groups = useMemo<string[]>(() => {
    const names = (rawChildren || []).map((group: HeatmapNode) => String(group.name));
    return Array.from(new Set<string>(names)).sort();
  }, [rawChildren]);
  const categoryLeafIndex = useMemo(
    () => sourceTree ? indexCategoryLeaves(sourceTree) : new Map<string, HeatmapData[]>(),
    [sourceTree],
  );
  const hasContent = !!renderTree?.children?.length && dimensions.width > 0;

  const handleCategoryHover = useCallback((anchor: CategoryAnchor | null) => {
    popoverHostRef.current?.handleCategoryHover(anchor);
  }, []);
  const moveCategoryPanel = useCallback((x: number, y: number) => {
    popoverHostRef.current?.moveCategoryPanel(x, y);
  }, []);
  const handleLeafHover = useCallback((leaf: HeatmapData | null) => {
    popoverHostRef.current?.handleLeafHover(leaf);
  }, []);
  const handleHoverInvalidated = useCallback(() => {
    popoverHostRef.current?.handleHoverInvalidated();
  }, []);
  const handleCategoryClick = useCallback((anchor: CategoryAnchor) => {
    popoverHostRef.current?.handleCategoryClick(anchor);
  }, []);
  const handleCategoryDrillDown = useCallback((anchor: CategoryAnchor) => {
    popoverHostRef.current?.clear();
    setFocusedPath((current) => {
      const existingIndex = current.findIndex((entry) => entry.id === anchor.id);
      if (existingIndex >= 0) return current.slice(0, existingIndex + 1);
      if (!sourceTree || !findMapCategory(renderTree || sourceTree, anchor.id)) return current;
      return [...current, { id: anchor.id, name: anchor.name }];
    });
  }, [renderTree, sourceTree]);
  const handleMapNavigateBack = useCallback(() => {
    setFocusedPath((current) => current.length ? current.slice(0, -1) : current);
    popoverHostRef.current?.clear();
  }, []);
  const handlePinnedCategoryChange = useCallback((id: string | null) => {
    setPinnedCategoryId((prev) => (prev === id ? prev : id));
  }, []);

  const content = (
    <section
      ref={panelRef}
      role={isFullscreen ? 'dialog' : undefined}
      aria-modal={isFullscreen || undefined}
      aria-label={isFullscreen ? t('heatmap.fullscreenAria') : t('heatmap.aria')}
      className={`cm-heatmap cm-heatmap--terminal ${sidebarCollapsed ? 'is-sidebar-collapsed' : ''} min-w-0 max-w-full font-sans ${isFullscreen ? 'cm-map-fullscreen fixed inset-0 z-50 bg-[#060a11]' : 'relative w-full overflow-hidden'}`}
      data-cm-route-reveal="surface"
    >
      <aside className={`cm-heatmap-sidebar ${sidebarCollapsed ? 'is-collapsed' : ''}`} aria-label={t('heatmap.controlsAria')}>
        <header className="cm-heatmap-sidebar-head">
          <div className="cm-heatmap-sidebar-title-row">
            {!sidebarCollapsed && <div><span>{t('heatmap.eyebrow')}</span><h2>{t('heatmap.title')}</h2></div>}
            <div className="cm-heatmap-sidebar-actions">
              <button
                type="button"
                className="cm-heatmap-fullscreen-button cm-heatmap-collapse-button"
                data-testid="heatmap-sidebar-toggle"
                onClick={() => setSidebarCollapsed((current) => !current)}
                aria-expanded={!sidebarCollapsed}
                aria-label={sidebarCollapsed ? t('heatmap.expandSidebar') : t('heatmap.collapseSidebar')}
                title={sidebarCollapsed ? t('heatmap.expandSidebar') : t('heatmap.collapseSidebar')}
              >
                {sidebarCollapsed ? <PanelLeftOpen size={15} aria-hidden="true" /> : <PanelLeftClose size={15} aria-hidden="true" />}
              </button>
              <button ref={fullscreenButtonRef} type="button" className="cm-heatmap-fullscreen-button" onClick={() => setIsFullscreen((current) => !current)} aria-pressed={isFullscreen} aria-label={isFullscreen ? t('heatmap.exitFullscreen') : t('heatmap.openFullscreen')} title={isFullscreen ? t('heatmap.exitFullscreen') : t('heatmap.openFullscreen')}>
                {isFullscreen ? <Minimize2 size={15} aria-hidden="true"/> : <Maximize2 size={15} aria-hidden="true"/>}
              </button>
            </div>
          </div>
          {!sidebarCollapsed && (
            <p>{rawData
              ? <>{groups.length} {t('heatmap.sectors')} <i aria-hidden="true">/</i> {meta.payload_count ?? 0} {t('heatmap.instruments')}</>
              : isLoading || meta.refresh_in_progress ? t('heatmap.loadingSnapshot') : t('heatmap.noSnapshot')}</p>
          )}
        </header>

        {!sidebarCollapsed && (
          <HeatmapFilters
            groupFilter={groupFilter}
            setGroupFilter={setGroupFilter}
            sortFilter={sortFilter}
            setSortFilter={setSortFilter}
            view={view}
            setView={setView}
            availableGroups={groups}
            meta={meta}
            hasSnapshot={!!rawData}
            sessionInfo={sessionInfo}
          />
        )}

        {!sidebarCollapsed && meta.refresh_error && <p className="cm-heatmap-error">{t('heatmap.refreshError')}</p>}
      </aside>

      <div className="cm-heatmap-main">
        <div
          ref={containerRef}
          className="cm-heatmap-stage relative min-w-0 flex-1"
          data-cm-no-sound="true"
        >
          {isError && hasContent && (
            <p className="cm-news-updating pointer-events-none" role="status">
              {t('heatmap.refreshFailedInline')}
            </p>
          )}
          {isError && !hasContent ? (
            <ViewState kind="error" title={t('heatmap.loadErrorTitle')} description={t('heatmap.loadErrorDesc')} action={<RefreshButton onClick={() => refetch()} busy={isFetching} label={t('heatmap.retry')}/>} compact/>
          ) : !hasContent ? (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-sm text-slate-500">
              {(isLoading || meta.refresh_in_progress) && <span className="h-6 w-6 animate-spin rounded-full border-2 border-slate-700 border-t-copper-400" />}
              <span>{isLoading || meta.refresh_in_progress ? t('heatmap.preparingSnapshot') : t('heatmap.noFilterMatch')}</span>
            </div>
          ) : (
            <>
              {focusedPath.length > 0 && (
                <nav
                  aria-label={t('heatmap.breadcrumbAria')}
                  className="absolute left-3 top-3 z-20 flex max-w-[calc(100%-1.5rem)] items-center gap-1 overflow-x-auto rounded-md border border-slate-700/80 bg-slate-950/90 px-2 py-1 text-xs text-slate-300 shadow backdrop-blur"
                >
                  <button type="button" className="shrink-0 hover:text-white" onClick={() => setFocusedPath([])}>{t('heatmap.market')}</button>
                  {focusedPath.map((entry, index) => (
                    <React.Fragment key={entry.id}>
                      <span aria-hidden="true" className="text-slate-600">/</span>
                      <button
                        type="button"
                        className="shrink-0 hover:text-white"
                        aria-current={index === focusedPath.length - 1 ? 'page' : undefined}
                        onClick={() => setFocusedPath((current) => current.slice(0, index + 1))}
                      >
                        {localizeHeatmapGroup(entry.name, readyLocale, t)}
                      </button>
                    </React.Fragment>
                  ))}
                </nav>
              )}
              <Profiler
                id="MarketHeatmap"
                onRender={(_id, phase, actualDuration) => recordCommit(phase, actualDuration)}
              >
                <HeatmapTreemap
                  key={focusedPath.map((entry) => entry.id).join('/') || 'market-root'}
                  data={renderTree!}
                  width={dimensions.width}
                  height={dimensions.height}
                  zoom={1}
                  resetKey={view}
                  hoveredCategoryId={pinnedCategoryId}
                  onCategoryHover={handleCategoryHover}
                  onCategoryPointerMove={moveCategoryPanel}
                  onLeafHover={handleLeafHover}
                  onHoverInvalidated={handleHoverInvalidated}
                  onCategoryDrillDown={handleCategoryDrillDown}
                  onNavigateBack={focusedPath.length ? handleMapNavigateBack : undefined}
                  onCategoryClick={handleCategoryClick}
                  marketSession={sessionInfo.session}
                />
              </Profiler>
            </>
          )}
          <HeatmapPopoverHost
            ref={popoverHostRef}
            categoryLeafIndex={categoryLeafIndex}
            sourceTree={sourceTree}
            renderTree={renderTree}
            focusedPath={focusedPath}
            view={view}
            onDrillDown={handleCategoryDrillDown}
            onPinnedCategoryChange={handlePinnedCategoryChange}
          />
        </div>
        <footer className="cm-heatmap-footer">
          <span>{t('heatmap.hintZoom')} <i/> {t('heatmap.hintPan')} <i/> {t('heatmap.hintInspect')} <i/> {t('heatmap.hintDrill')}</span>
          <a href="https://www.logo.dev" target="_blank" rel="noopener">{t('heatmap.logosBy')}</a>
        </footer>
      </div>
    </section>
  );
  return isFullscreen ? createPortal(content, document.body) : content;
};

export default HeatmapPanel;
