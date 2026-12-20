import React, { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  createTreemapHierarchy,
  HEATMAP_MAX_ZOOM,
  layoutTreemap,
  type HeatmapData,
  type HeatmapNode,
  type LayoutNode,
} from './heatmap-layout';
import { CategoryTiles, LeafTiles } from './HeatmapTiles';
import { revealTierLogos } from './CompanyLogo';
import { heatmapMetrics, recordLayout } from './performance';
import type { MarketSession } from './heatmap-utils';
import { usePreferences } from '../../contexts/PreferencesContext';

const MIN_ZOOM = 1;
const MAX_ZOOM = HEATMAP_MAX_ZOOM;
/**
 * A page scroll moves the map under a stationary pointer, but browsers only
 * re-resolve hover lazily (and inconsistently). Ignore scroll-born boundary
 * events for this long so the fixed-position category card cannot re-open
 * while the page is still moving.
 */
const HOVER_SCROLL_SUPPRESS_MS = 200;

/** An element shown only while the camera scale is within [minScale, maxScale). */
interface LodEntry {
  element: HTMLElement;
  minScale: number;
  maxScale: number;
}

interface LodIndex {
  entries: LodEntry[];
  /** Every finite range boundary, sorted ascending, for incremental updates. */
  boundaries: Array<{ scale: number; entry: LodEntry }>;
}

function buildLodIndex(surface: HTMLElement): LodIndex {
  const entries = Array.from(surface.querySelectorAll<HTMLElement>('[data-hm-lod-min]')).map((element) => {
    const min = Number(element.dataset.hmLodMin);
    const max = element.dataset.hmLodMax == null ? Number.NaN : Number(element.dataset.hmLodMax);
    return {
      element,
      minScale: Number.isFinite(min) ? min : 1,
      maxScale: Number.isFinite(max) ? max : Number.POSITIVE_INFINITY,
    };
  });
  const boundaries: LodIndex['boundaries'] = [];
  for (const entry of entries) {
    boundaries.push({ scale: entry.minScale, entry });
    if (Number.isFinite(entry.maxScale)) boundaries.push({ scale: entry.maxScale, entry });
  }
  boundaries.sort((a, b) => a.scale - b.scale);
  return { entries, boundaries };
}

function applyLodVisibility(entry: LodEntry, scale: number) {
  const visibility = entry.minScale <= scale && scale < entry.maxScale ? 'visible' : 'hidden';
  if (entry.element.style.visibility !== visibility) {
    entry.element.style.visibility = visibility;
    if (visibility === 'visible') revealTierLogos(entry.element);
  }
}

function firstBoundaryAbove(boundaries: LodIndex['boundaries'], scale: number) {
  let low = 0;
  let high = boundaries.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (boundaries[middle].scale <= scale) low = middle + 1;
    else high = middle;
  }
  return low;
}

export interface CategoryAnchor {
  id: string;
  name: string;
  depth: number;
  pointer?: { x: number; y: number };
  isLeafTap?: boolean;
  tappedLeaf?: HeatmapData;
  rect: { left: number; top: number; right: number; bottom: number; width: number; height: number };
  containerRect: { left: number; top: number; right: number; bottom: number; width: number; height: number };
}

interface Props {
  data: HeatmapNode;
  width: number;
  height: number;
  zoom: number;
  hoveredCategoryId: string | null;
  onCategoryHover: (anchor: CategoryAnchor | null) => void;
  onCategoryPointerMove?: (x: number, y: number) => void;
  onLeafHover?: (leaf: HeatmapData | null) => void;
  onCategoryClick?: (anchor: CategoryAnchor) => void;
  onCategoryDrillDown?: (anchor: CategoryAnchor) => void;
  onNavigateBack?: () => void;
  onZoomDelta?: (delta: number) => void;
  /** Hover was invalidated without a pointer transition (e.g. page scroll). */
  onHoverInvalidated?: () => void;
  resetKey?: string | number;
  marketSession?: MarketSession;
}

interface ZoomCamera {
  scale: number;
  x: number;
  y: number;
}

function clampCamera(camera: ZoomCamera, scroller: HTMLDivElement, contentWidth: number, contentHeight: number): ZoomCamera {
  const viewWidth = contentWidth > 0 ? contentWidth : (scroller.clientWidth || contentWidth);
  const viewHeight = contentHeight > 0 ? contentHeight : (scroller.clientHeight || contentHeight);
  const minX = Math.min(0, viewWidth - contentWidth * camera.scale);
  const minY = Math.min(0, viewHeight - contentHeight * camera.scale);
  return {
    scale: camera.scale,
    x: Math.max(minX, Math.min(0, camera.x)),
    y: Math.max(minY, Math.min(0, camera.y)),
  };
}

function localPoint(scroller: HTMLDivElement, clientX: number, clientY: number, fallbackWidth = 0, fallbackHeight = 0) {
  const bounds = scroller.getBoundingClientRect();
  const clientWidth = fallbackWidth > 0 ? fallbackWidth : (scroller.clientWidth || bounds.width || 1);
  const clientHeight = fallbackHeight > 0 ? fallbackHeight : (scroller.clientHeight || bounds.height || 1);
  return {
    x: (clientX - bounds.left) * clientWidth / Math.max(bounds.width, 1),
    y: (clientY - bounds.top) * clientHeight / Math.max(bounds.height, 1),
  };
}

function rectForNode(
  node: LayoutNode,
  scroller: HTMLDivElement,
  camera: ZoomCamera,
  contentWidth?: number,
  contentHeight?: number,
): CategoryAnchor['rect'] {
  const bounds = scroller.getBoundingClientRect();
  const clientWidth = (contentWidth && contentWidth > 0) ? contentWidth : (scroller.clientWidth || bounds.width || 1);
  const clientHeight = (contentHeight && contentHeight > 0) ? contentHeight : (scroller.clientHeight || bounds.height || 1);
  const screenScaleX = clientWidth > 0 ? bounds.width / clientWidth : 1;
  const screenScaleY = clientHeight > 0 ? bounds.height / clientHeight : 1;
  const left = bounds.left + (node.x0 * camera.scale + camera.x) * screenScaleX;
  const top = bounds.top + (node.y0 * camera.scale + camera.y) * screenScaleY;
  const width = (node.x1 - node.x0) * camera.scale * screenScaleX;
  const height = (node.y1 - node.y0) * camera.scale * screenScaleY;
  return { left, top, right: left + width, bottom: top + height, width, height };
}

const HeatmapTreemap = memo(function HeatmapTreemap({
  data,
  width,
  height,
  zoom,
  hoveredCategoryId,
  onCategoryHover,
  onCategoryPointerMove,
  onLeafHover,
  onCategoryClick,
  onCategoryDrillDown,
  onNavigateBack,
  onZoomDelta,
  onHoverInvalidated,
  resetKey,
  marketSession = 'closed',
}: Props) {
  const { t } = usePreferences();
  const scrollRef = useRef<HTMLDivElement>(null);
  const surfaceRef = useRef<HTMLDivElement>(null);
  const categoryOverlayRef = useRef<HTMLDivElement>(null);
  const leafOverlayRef = useRef<HTMLDivElement>(null);
  const hoverOverlayFrameRef = useRef<number | null>(null);
  const pendingHoverOverlayRef = useRef<{ categoryId: string | null; leafId: string | null }>({
    categoryId: null,
    leafId: null,
  });
  const lodRef = useRef<LodIndex>({ entries: [], boundaries: [] });
  const lodScaleRef = useRef<number | null>(null);
  const activeLeafRef = useRef<string | null>(null);
  const activeCategoryRef = useRef<string | null>(null);
  const [settledScale, setSettledScale] = useState(zoom);
  const lodUnlocked = settledScale > MIN_ZOOM;
  const [layoutZoom, setLayoutZoom] = useState(zoom);
  const visualScale = zoom !== layoutZoom ? zoom / layoutZoom : 1;

  useEffect(() => {
    if (zoom === layoutZoom) return;
    const timer = window.setTimeout(() => {
      setLayoutZoom(zoom);
      heatmapMetrics().resizeLayouts += 1;
    }, 120);
    return () => window.clearTimeout(timer);
  }, [zoom, layoutZoom]);

  const zoomTargetRef = useRef(zoom);
  const previousZoomPropRef = useRef(zoom);
  const cameraRef = useRef<ZoomCamera>({ scale: zoom, x: 0, y: 0 });
  const zoomAnchorRef = useRef<{ x: number; y: number; contentX: number; contentY: number } | null>(null);
  const zoomFrameRef = useRef<number | null>(null);
  const lastZoomFrameTimeRef = useRef<number | null>(null);
  const zoomingRef = useRef(false);
  const lastPointerRef = useRef<{ x: number; y: number } | null>(null);
  const hoverScrollSuppressedRef = useRef(false);
  const hoverScrollTimerRef = useRef<number | null>(null);
  const hoverInvalidatedRef = useRef(false);
  const startZoomAnimationRef = useRef<() => void>(() => {});
  const dragRef = useRef<{
    pointerId: number; startX: number; startY: number; x: number; y: number; scaleX: number; scaleY: number; moved: boolean;
  } | null>(null);
  const suppressClickRef = useRef(false);
  const lastPointerTypeRef = useRef<string>('mouse');
  const dimensionsRef = useRef({ width, height });
  dimensionsRef.current = { width, height };

  // Hierarchy construction only follows data; resquarify reuses its topology on resize.
  const hierarchyRoot = useMemo(() => createTreemapHierarchy(data), [data]);
  const layout = useMemo(() => {
    const started = performance.now();
    const next = layoutTreemap(hierarchyRoot, width, height);
    recordLayout(performance.now() - started);
    heatmapMetrics().resizeLayouts += 1;
    return next;
  }, [hierarchyRoot, height, width]);
  const leaves = useMemo(() => layout.leaves(), [layout]);
  const parents = useMemo(
    () => layout.descendants().filter((node) => node.depth > 0 && node.children) as LayoutNode[],
    [layout],
  );
  const leafEntries = useMemo(() => {
    const occurrences = new Map<string, number>();
    return leaves.map((leaf) => {
      const item = leaf.data as HeatmapData;
      const parent = leaf.parent as LayoutNode | null;
      const parentData = parent?.data as HeatmapNode | undefined;
      const parentId = parent
        ? String(parentData?.id || `${parent.depth}-${parentData?.name || parent.data.name}`)
        : 'root';
      const baseId = String(item.id || item.name);
      const collisionKey = `${parentId}/${baseId}`;
      const occurrence = occurrences.get(collisionKey) || 0;
      occurrences.set(collisionKey, occurrence + 1);
      return {
        leaf,
        parentId,
        renderId: occurrence ? `${collisionKey}#${occurrence}` : collisionKey,
      };
    });
  }, [leaves]);
  const leafById = useMemo(
    () => new Map(leafEntries.map(({ leaf, renderId }) => [renderId, leaf])),
    [leafEntries],
  );
  const categoryById = useMemo(() => new Map(parents.map((node) => {
    const nodeData = node.data as HeatmapNode;
    return [String(nodeData.id || `${node.depth}-${nodeData.name}`), node] as const;
  })), [parents]);
  const pinnedCategoryNode = hoveredCategoryId ? categoryById.get(hoveredCategoryId) : undefined;

  const applyOverlayBox = (
    overlay: HTMLDivElement | null,
    node: LayoutNode | undefined,
    activeId: string | null,
  ) => {
    if (!overlay) return;
    if (!node || !activeId) {
      if (overlay.style.opacity !== '0') overlay.style.opacity = '0';
      if (overlay.dataset.hmActiveId !== undefined) delete overlay.dataset.hmActiveId;
      return;
    }
    overlay.style.transform = `translate3d(${node.x0}px, ${node.y0}px, 0)`;
    overlay.style.width = `${Math.max(0, node.x1 - node.x0)}px`;
    overlay.style.height = `${Math.max(0, node.y1 - node.y0)}px`;
    overlay.style.opacity = '1';
    overlay.dataset.hmActiveId = activeId;
  };

  const setHoverOverlayVisual = useCallback((categoryId: string | null, leafId: string | null) => {
    const prev = pendingHoverOverlayRef.current;
    if (prev.categoryId === categoryId && prev.leafId === leafId) return;
    pendingHoverOverlayRef.current = { categoryId, leafId };
    if (hoverOverlayFrameRef.current !== null) return;
    hoverOverlayFrameRef.current = window.requestAnimationFrame(() => {
      hoverOverlayFrameRef.current = null;
      const target = pendingHoverOverlayRef.current;
      applyOverlayBox(
        categoryOverlayRef.current,
        target.categoryId ? categoryById.get(target.categoryId) : undefined,
        target.categoryId,
      );
      applyOverlayBox(
        leafOverlayRef.current,
        target.leafId ? leafById.get(target.leafId) : undefined,
        target.leafId,
      );
    });
  }, [categoryById, leafById]);

  const syncSettledLod = useCallback((scale: number) => {
    setSettledScale((prev) => {
      const prevUnlocked = prev > MIN_ZOOM;
      const nextUnlocked = scale > MIN_ZOOM;
      if (prevUnlocked === nextUnlocked) return prev;
      return scale;
    });
  }, []);

  const updateTileVisibility = useCallback((scale: number) => {
    const { entries, boundaries } = lodRef.current;
    const previous = lodScaleRef.current;
    lodScaleRef.current = scale;
    if (previous === null) {
      for (const entry of entries) applyLodVisibility(entry, scale);
      return;
    }
    if (previous === scale) return;
    // Only elements with a [min, max) boundary in (low, high] can change.
    const low = Math.min(previous, scale);
    const high = Math.max(previous, scale);
    let index = firstBoundaryAbove(boundaries, low);
    while (index < boundaries.length && boundaries[index].scale <= high) {
      applyLodVisibility(boundaries[index].entry, scale);
      index += 1;
    }
  }, []);

  const applyCamera = useCallback((next: ZoomCamera) => {
    const scroller = scrollRef.current;
    const surface = surfaceRef.current;
    if (!scroller || !surface) return;
    const { width: contentWidth, height: contentHeight } = dimensionsRef.current;
    const camera = clampCamera(next, scroller, contentWidth, contentHeight);
    cameraRef.current = camera;
    const isZoomed = camera.scale > MIN_ZOOM;
    const zoomedValue = String(isZoomed);
    if (scroller.dataset.zoomed !== zoomedValue) scroller.dataset.zoomed = zoomedValue;
    const touchAction = isZoomed ? 'none' : 'auto';
    if (scroller.style.touchAction !== touchAction) scroller.style.touchAction = touchAction;
    // Transform the stable treemap geometry directly.
    surface.style.transform = `matrix(${camera.scale}, 0, 0, ${camera.scale}, ${camera.x}, ${camera.y})`;
    // Reveal labels at the exact zoom scale where they fit when not actively animating.
    // Mutating inline style visibility on hundreds of elements during 60/120fps zoom animation
    // causes layout thrashing, style recalculations, and kicks off async image loading.
    // When the zoom animation settles, finishZoom performs a single clean LOD reconciliation.
    if (!zoomingRef.current) {
      updateTileVisibility(camera.scale);
    }
  }, [updateTileVisibility]);

  const setZoomedTarget = (target: number) => {
    zoomTargetRef.current = target;
  };

  const startZoomAnimation = () => {
    if (zoomFrameRef.current !== null) return;
    zoomingRef.current = true;
    const surface = surfaceRef.current;
    if (surface) surface.style.pointerEvents = 'none';
    lastZoomFrameTimeRef.current = performance.now();
    const finishZoom = () => {
      if (surface) surface.style.pointerEvents = '';
      zoomAnchorRef.current = null;
      zoomFrameRef.current = null;
      lastZoomFrameTimeRef.current = null;
      zoomingRef.current = false;
      const scroller = scrollRef.current;
      updateTileVisibility(cameraRef.current.scale);
      syncSettledLod(cameraRef.current.scale);

      // A stationary pointer can move over new cells as the map is transformed.
      // Defer hover work until the camera settles, then resolve the final cell once.
      const pointer = lastPointerRef.current;
      if (pointer && scroller && typeof document.elementFromPoint === 'function') {
        const targetElement = document.elementFromPoint(pointer.x, pointer.y);
        if (
          targetElement
          && scroller.contains(targetElement)
          && targetElement.closest('[data-hm-leaf-id],[data-hm-category-id]')
        ) {
          activeLeafRef.current = null;
          activeCategoryRef.current = null;
          targetElement.dispatchEvent(new PointerEvent('pointerover', {
            bubbles: true,
            clientX: pointer.x,
            clientY: pointer.y,
            pointerId: 1,
            pointerType: 'mouse',
            isPrimary: true,
          }));
          return;
        }
      }
      setHoverOverlayVisual(null, null);
      activeLeafRef.current = null;
      activeCategoryRef.current = null;
      onLeafHover?.(null);
      onCategoryHover(null);
    };
    const applyTarget = () => {
      const target = zoomTargetRef.current;
      const current = cameraRef.current;
      const anchor = zoomAnchorRef.current;
      applyCamera({
        scale: target,
        x: anchor ? anchor.x - anchor.contentX * target : current.x,
        y: anchor ? anchor.y - anchor.contentY * target : current.y,
      });
      finishZoom();
    };

    if (typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)')?.matches) {
      applyTarget();
      return;
    }

    const animate = (timestamp: number) => {
      const previous = lastZoomFrameTimeRef.current ?? timestamp;
      const elapsed = Math.min(48, Math.max(1, timestamp - previous));
      lastZoomFrameTimeRef.current = timestamp;
      const current = cameraRef.current;
      const target = zoomTargetRef.current;
      // Snappy decay with ~38ms time constant for a smooth, stutter-free zoom animation like Finviz
      const nextScale = current.scale + (target - current.scale) * (1 - Math.exp(-elapsed / 38));
      const finished = Math.abs(target - nextScale) < 0.002;
      const scale = finished ? target : nextScale;
      const anchor = zoomAnchorRef.current;
      applyCamera({
        scale,
        x: anchor ? anchor.x - anchor.contentX * scale : current.x,
        y: anchor ? anchor.y - anchor.contentY * scale : current.y,
      });
      if (finished) {
        finishZoom();
        return;
      }
      zoomFrameRef.current = window.requestAnimationFrame(animate);
    };

    zoomFrameRef.current = window.requestAnimationFrame(animate);
  };
  startZoomAnimationRef.current = startZoomAnimation;

  const centerAnchor = () => {
    const scroller = scrollRef.current;
    if (!scroller) return null;
    const camera = cameraRef.current;
    const { width: contentWidth, height: contentHeight } = dimensionsRef.current;
    const x = (scroller.clientWidth || contentWidth || 1) / 2;
    const y = (scroller.clientHeight || contentHeight || 1) / 2;
    return {
      x,
      y,
      contentX: (x - camera.x) / camera.scale,
      contentY: (y - camera.y) / camera.scale,
    };
  };


  useLayoutEffect(() => {
    const surface = surfaceRef.current;
    if (!surface) return;
    // Newly rendered tiles carry visibility for scale 1; a null previous scale
    // forces a full pass so a zoomed camera is reconciled immediately.
    lodRef.current = buildLodIndex(surface);
    lodScaleRef.current = null;
    applyCamera(cameraRef.current);
    const pending = pendingHoverOverlayRef.current;
    applyOverlayBox(
      categoryOverlayRef.current,
      pending.categoryId ? categoryById.get(pending.categoryId) : undefined,
      pending.categoryId,
    );
    applyOverlayBox(
      leafOverlayRef.current,
      pending.leafId ? leafById.get(pending.leafId) : undefined,
      pending.leafId,
    );
  }, [applyCamera, categoryById, height, leafById, leafEntries, lodUnlocked, parents, width]);

  useEffect(() => {
    if (zoom === previousZoomPropRef.current) return;
    previousZoomPropRef.current = zoom;
    if (Math.abs(zoom - zoomTargetRef.current) < 0.001) return;
    zoomAnchorRef.current = centerAnchor();
    setZoomedTarget(Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, zoom)));
    startZoomAnimationRef.current();
  }, [zoom]);

  const previousResetKeyRef = useRef(resetKey);
  useEffect(() => {
    if (Object.is(resetKey, previousResetKeyRef.current)) return;
    previousResetKeyRef.current = resetKey;
    if (zoomTargetRef.current === MIN_ZOOM) return;
    zoomAnchorRef.current = centerAnchor();
    setZoomedTarget(MIN_ZOOM);
    startZoomAnimationRef.current();
  }, [resetKey]);

  useEffect(() => () => {
    if (zoomFrameRef.current !== null) window.cancelAnimationFrame(zoomFrameRef.current);
    if (hoverOverlayFrameRef.current !== null) window.cancelAnimationFrame(hoverOverlayFrameRef.current);
    zoomFrameRef.current = null;
    hoverOverlayFrameRef.current = null;
    lastZoomFrameTimeRef.current = null;
    zoomingRef.current = false;
  }, []);

  useEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      lastPointerRef.current = { x: event.clientX, y: event.clientY };
      const { width: contentWidth, height: contentHeight } = dimensionsRef.current;
      const pointer = localPoint(element, event.clientX, event.clientY, contentWidth, contentHeight);
      const zoomExponent = Math.max(-0.34, Math.min(0.34, -event.deltaY * 0.0021));
      if (Math.abs(zoomExponent) < 0.005) return;

      const currentTarget = zoomTargetRef.current;
      const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, +(currentTarget * Math.exp(zoomExponent)).toFixed(2)));
      if (nextZoom === currentTarget) {
        if (zoomExponent < 0 && currentTarget <= MIN_ZOOM) onNavigateBack?.();
        return;
      }

      const camera = cameraRef.current;
      zoomAnchorRef.current = {
        x: pointer.x,
        y: pointer.y,
        contentX: (pointer.x - camera.x) / camera.scale,
        contentY: (pointer.y - camera.y) / camera.scale,
      };

      setZoomedTarget(nextZoom);
      startZoomAnimationRef.current();
      onZoomDelta?.(nextZoom - currentTarget);
    };
    element.addEventListener('wheel', wheel, { passive: false });
    let pinchStartDist = 0;
    let pinchStartScale = MIN_ZOOM;
    let pinchAnchor: { x: number; y: number; contentX: number; contentY: number } | null = null;
    const touchStart = (event: TouchEvent) => {
      if (event.touches.length !== 2) return;
      const [t1, t2] = [event.touches[0], event.touches[1]];
      pinchStartDist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
      if (pinchStartDist < 8) return;
      pinchStartScale = cameraRef.current.scale;
      const midX = (t1.clientX + t2.clientX) / 2;
      const midY = (t1.clientY + t2.clientY) / 2;
      const { width: contentWidth, height: contentHeight } = dimensionsRef.current;
      const pointer = localPoint(element, midX, midY, contentWidth, contentHeight);
      const camera = cameraRef.current;
      pinchAnchor = {
        x: pointer.x,
        y: pointer.y,
        contentX: (pointer.x - camera.x) / camera.scale,
        contentY: (pointer.y - camera.y) / camera.scale,
      };
    };
    const touchMove = (event: TouchEvent) => {
      if (event.touches.length !== 2 || !pinchAnchor || pinchStartDist < 8) return;
      event.preventDefault();
      const [t1, t2] = [event.touches[0], event.touches[1]];
      const dist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
      const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, +(pinchStartScale * (dist / pinchStartDist)).toFixed(2)));
      zoomTargetRef.current = nextZoom;
      applyCamera({
        scale: nextZoom,
        x: pinchAnchor.x - pinchAnchor.contentX * nextZoom,
        y: pinchAnchor.y - pinchAnchor.contentY * nextZoom,
      });
    };
    const touchEnd = () => {
      pinchStartDist = 0;
      pinchAnchor = null;
      updateTileVisibility(cameraRef.current.scale);
      syncSettledLod(cameraRef.current.scale);
    };
    element.addEventListener('touchstart', touchStart, { passive: true });
    element.addEventListener('touchmove', touchMove, { passive: false });
    element.addEventListener('touchend', touchEnd, { passive: true });
    element.addEventListener('touchcancel', touchEnd, { passive: true });
    return () => {
      element.removeEventListener('wheel', wheel);
      element.removeEventListener('touchstart', touchStart);
      element.removeEventListener('touchmove', touchMove);
      element.removeEventListener('touchend', touchEnd);
      element.removeEventListener('touchcancel', touchEnd);
    };
  }, [applyCamera, onNavigateBack, onZoomDelta, syncSettledLod, updateTileVisibility]);

  // Hover belongs to the map's live position. A scroll moves the map under a
  // stationary pointer, so drop the hover immediately instead of leaving the
  // fixed-position card floating over unrelated sections until the next
  // pointer event (boundary events on scroll are late or absent).
  useEffect(() => {
    const invalidate = (event: Event) => {
      const scroller = scrollRef.current;
      // Ignore scrollers that cannot move the map (e.g. the pinned peer list).
      if (event.target instanceof Node && scroller && !event.target.contains(scroller)) return;
      hoverScrollSuppressedRef.current = true;
      hoverInvalidatedRef.current = true;
      if (hoverScrollTimerRef.current !== null) window.clearTimeout(hoverScrollTimerRef.current);
      hoverScrollTimerRef.current = window.setTimeout(() => {
        hoverScrollTimerRef.current = null;
        hoverScrollSuppressedRef.current = false;
      }, HOVER_SCROLL_SUPPRESS_MS);
      if (!activeCategoryRef.current && !activeLeafRef.current) return;
      activeCategoryRef.current = null;
      activeLeafRef.current = null;
      setHoverOverlayVisual(null, null);
      onLeafHover?.(null);
      onHoverInvalidated?.();
    };
    window.addEventListener('scroll', invalidate, { capture: true, passive: true });
    return () => {
      window.removeEventListener('scroll', invalidate, { capture: true });
      if (hoverScrollTimerRef.current !== null) {
        window.clearTimeout(hoverScrollTimerRef.current);
        hoverScrollTimerRef.current = null;
      }
    };
  }, [onHoverInvalidated, onLeafHover, setHoverOverlayVisual]);

  const anchorFor = (
    id: string,
    pointer?: { x: number; y: number },
    rectOverride?: CategoryAnchor['rect'],
  ): CategoryAnchor | null => {
    const node = categoryById.get(id);
    const scroller = scrollRef.current;
    if (!node || !scroller) return null;
    const bounds = scroller.getBoundingClientRect();
    return {
      id,
      name: String(node.data.name),
      depth: node.depth,
      pointer,
      rect: rectOverride || rectForNode(node, scroller, cameraRef.current, dimensionsRef.current.width, dimensionsRef.current.height),
      containerRect: {
        left: bounds.left, top: bounds.top, right: bounds.right, bottom: bounds.bottom,
        width: bounds.width, height: bounds.height,
      },
    };
  };

  const targetData = (target: EventTarget | null) =>
    target instanceof Element ? target.closest<HTMLElement>('[data-hm-leaf-id],[data-hm-category-id]') : null;

  // Boundary events born from a scroll arrive as mouse pointers; a touch tap
  // that follows a scroll must still be able to open the card.
  const suppressScrollHover = (pointerType: string) =>
    pointerType !== 'touch' && hoverScrollSuppressedRef.current;

  const showCategory = (
    id: string | undefined,
    x?: number,
    y?: number,
    rectOverride?: CategoryAnchor['rect'],
    forceAnchorUpdate = false,
    leafId: string | null = null,
  ) => {
    if (!id) return;
    setHoverOverlayVisual(id, leafId);
    if (x != null && y != null) onCategoryPointerMove?.(x, y);
    if (activeCategoryRef.current === id && !forceAnchorUpdate) return;
    activeCategoryRef.current = id;
    const anchor = anchorFor(id, x != null && y != null ? { x, y } : undefined, rectOverride);
    if (anchor) onCategoryHover(anchor);
  };

  /** Resolve the cell under the pointer; true when one was found. */
  const resolveHoverTarget = (target: EventTarget | null, x: number, y: number) => {
    const cell = targetData(target);
    if (!cell) return false;
    const leafId = cell.dataset.hmLeafId;
    if (leafId) {
      const node = leafById.get(leafId);
      const leafChanged = activeLeafRef.current !== leafId;
      if (node && leafChanged) {
        activeLeafRef.current = leafId;
        onLeafHover?.(node.data as HeatmapData);
      }
      const scroller = scrollRef.current;
      showCategory(
        cell.dataset.hmParentId,
        x,
        y,
        node && scroller ? rectForNode(node, scroller, cameraRef.current, dimensionsRef.current.width, dimensionsRef.current.height) : undefined,
        leafChanged,
        leafId,
      );
    } else {
      if (activeLeafRef.current) {
        activeLeafRef.current = null;
        onLeafHover?.(null);
      }
      showCategory(cell.dataset.hmCategoryId, x, y, undefined, false, null);
    }
    return true;
  };

  const onPointerOver = (event: React.PointerEvent<HTMLDivElement>) => {
    lastPointerRef.current = { x: event.clientX, y: event.clientY };
    if (zoomingRef.current) return;
    if (suppressScrollHover(event.pointerType)) return;
    if (resolveHoverTarget(event.target, event.clientX, event.clientY)) hoverInvalidatedRef.current = false;
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    lastPointerRef.current = { x: event.clientX, y: event.clientY };
    const drag = dragRef.current;
    const element = scrollRef.current;
    if (!drag && zoomingRef.current) return;
    if (drag && element && drag.pointerId === event.pointerId) {
      const deltaX = event.clientX - drag.startX;
      const deltaY = event.clientY - drag.startY;
      if (!drag.moved && Math.hypot(deltaX, deltaY) > 3) {
        drag.moved = true;
        activeLeafRef.current = null;
        setHoverOverlayVisual(null, null);
        onLeafHover?.(null);
        onCategoryHover(null);
      }
      if (drag.moved) {
        applyCamera({
          ...cameraRef.current,
          x: drag.x + deltaX * drag.scaleX,
          y: drag.y + deltaY * drag.scaleY,
        });
      }
      return;
    }
    if (hoverInvalidatedRef.current) {
      // A scroll cleared hover; the browser will not replay the boundary
      // events, so re-resolve on the first genuine move.
      if (suppressScrollHover(event.pointerType)) return;
      if (resolveHoverTarget(event.target, event.clientX, event.clientY)) hoverInvalidatedRef.current = false;
      return;
    }
    if (activeCategoryRef.current) onCategoryPointerMove?.(event.clientX, event.clientY);
  };

  const onPointerOut = (event: React.PointerEvent<HTMLDivElement>) => {
    if (zoomingRef.current) return;
    if (suppressScrollHover(event.pointerType)) return;
    const next = targetData(event.relatedTarget);
    const nextLeaf = next?.dataset.hmLeafId || null;
    const nextCategory = next?.dataset.hmParentId || next?.dataset.hmCategoryId || null;
    setHoverOverlayVisual(nextCategory, nextLeaf);
    if (nextLeaf !== activeLeafRef.current) {
      activeLeafRef.current = nextLeaf;
      if (nextLeaf) {
        const node = leafById.get(nextLeaf);
        if (node) {
          onLeafHover?.(node.data as HeatmapData);
          const scroller = scrollRef.current;
          showCategory(
            nextCategory || undefined,
            event.clientX,
            event.clientY,
            scroller ? rectForNode(node, scroller, cameraRef.current, dimensionsRef.current.width, dimensionsRef.current.height) : undefined,
            true,
            nextLeaf,
          );
        }
      } else if (nextCategory) {
        onLeafHover?.(null);
      }
    }
    if (nextCategory !== activeCategoryRef.current) {
      activeCategoryRef.current = nextCategory;
      if (nextCategory) {
        const anchor = anchorFor(nextCategory, { x: event.clientX, y: event.clientY });
        if (anchor) onCategoryHover(anchor);
      } else {
        onCategoryHover(null);
      }
    }
  };

  const activateCategory = (target: HTMLElement | null, clientX?: number, clientY?: number) => {
    if (!target || !onCategoryClick) return;
    const id = target.dataset.hmCategoryId;
    if (id) {
      const anchor = anchorFor(id, clientX != null && clientY != null ? { x: clientX, y: clientY } : undefined);
      if (anchor) onCategoryClick(anchor);
  
      return;
    }
    if ((lastPointerTypeRef.current === 'touch' || window.matchMedia?.('(pointer: coarse)').matches || window.innerWidth < 1024) && target.dataset.hmLeafId && target.dataset.hmParentId) {
      const node = leafById.get(target.dataset.hmLeafId);
      const scroller = scrollRef.current;
      if (node) {
        activeLeafRef.current = target.dataset.hmLeafId;
        onLeafHover?.(node.data as HeatmapData);
      }
      const rectOverride = node && scroller
        ? rectForNode(node, scroller, cameraRef.current, dimensionsRef.current.width, dimensionsRef.current.height)
        : undefined;
      const anchor = anchorFor(
        target.dataset.hmParentId,
        clientX != null && clientY != null ? { x: clientX, y: clientY } : undefined,
        rectOverride,
      );
      if (anchor) onCategoryClick({ ...anchor, isLeafTap: true, tappedLeaf: node?.data as HeatmapData | undefined });
    }




  };

  const finishDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    suppressClickRef.current = drag.moved;
    dragRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    delete event.currentTarget.dataset.panning;
  };

  return (
      <div
        ref={scrollRef}
      onScroll={(event) => {
        if (event.currentTarget.scrollLeft !== 0) event.currentTarget.scrollLeft = 0;
        if (event.currentTarget.scrollTop !== 0) event.currentTarget.scrollTop = 0;
      }}
      onPointerOver={onPointerOver}
      onPointerMove={onPointerMove}
      onPointerOut={onPointerOut}
      onPointerDown={(event) => {
        lastPointerTypeRef.current = event.pointerType || 'mouse';
        if (zoomTargetRef.current <= MIN_ZOOM || event.button !== 0 || !scrollRef.current) return;
        if (zoomFrameRef.current !== null) {
          window.cancelAnimationFrame(zoomFrameRef.current);
          zoomFrameRef.current = null;
          lastZoomFrameTimeRef.current = null;
          zoomAnchorRef.current = null;
          zoomTargetRef.current = cameraRef.current.scale;
          zoomingRef.current = false;
          if (surfaceRef.current) surfaceRef.current.style.pointerEvents = '';
          updateTileVisibility(cameraRef.current.scale);
          syncSettledLod(cameraRef.current.scale);
        }
        event.preventDefault();
        const bounds = event.currentTarget.getBoundingClientRect();
        const scaleX = event.currentTarget.clientWidth > 0 && bounds.width > 0
          ? event.currentTarget.clientWidth / bounds.width
          : 1;
        const scaleY = event.currentTarget.clientHeight > 0 && bounds.height > 0
          ? event.currentTarget.clientHeight / bounds.height
          : 1;
        dragRef.current = {
          pointerId: event.pointerId,
          startX: event.clientX,
          startY: event.clientY,
          x: cameraRef.current.x,
          y: cameraRef.current.y,
          scaleX,
          scaleY,
          moved: false,
        };
        event.currentTarget.setPointerCapture(event.pointerId);
        event.currentTarget.dataset.panning = 'true';
      }}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
      onClick={(event) => {
        if (suppressClickRef.current) {
          suppressClickRef.current = false;
          return;
        }
        activateCategory(targetData(event.target), event.clientX, event.clientY);
      }}
      onDoubleClick={(event) => {
        const target = targetData(event.target);
        const categoryId = target?.dataset.hmCategoryId;
        if (categoryId && onCategoryDrillDown) {
          const anchor = anchorFor(categoryId, { x: event.clientX, y: event.clientY });
          if (anchor) {
            event.preventDefault();
            onCategoryDrillDown(anchor);
          }
          return;
        }
        const leafId = target?.dataset.hmLeafId;
        const item = leafId ? leafById.get(leafId)?.data as HeatmapData | undefined : undefined;
        if (!item || item.aggregateCount) return;
        const ticker = item.name.trim().toUpperCase().replace(/\./g, '-');
        window.open(`https://finance.yahoo.com/quote/${encodeURIComponent(ticker)}`, '_blank', 'noopener,noreferrer');
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          const target = targetData(event.target);
          if (target?.dataset.hmCategoryId) {
            event.preventDefault();
            if (event.shiftKey && onCategoryDrillDown) {
              const anchor = anchorFor(target.dataset.hmCategoryId);
              if (anchor) onCategoryDrillDown(anchor);
            } else activateCategory(target);
          }
        }
      }}
      onFocus={(event) => {
        const target = targetData(event.target);
        const leafId = target?.dataset.hmLeafId;
        const node = leafId ? leafById.get(leafId) : undefined;
        if (node && target) {
          activeLeafRef.current = leafId || null;
          onLeafHover?.(node.data as HeatmapData);
          const scroller = scrollRef.current;
          showCategory(
            target.dataset.hmParentId,
            undefined,
            undefined,
            scroller ? rectForNode(node, scroller, cameraRef.current, dimensionsRef.current.width, dimensionsRef.current.height) : undefined,
            true,
            leafId || null,
          );
        } else {
          const id = target?.dataset.hmCategoryId;
          if (id) showCategory(id, undefined, undefined, undefined, false, null);
        }
      }}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) {
          setHoverOverlayVisual(null, null);
          onLeafHover?.(null);
          onCategoryHover(null);
        }
      }}
      aria-label={t('heatmap.treemapAria')}
      data-hm-session={marketSession}
      data-cm-no-sound="true"
      onDragStart={(event) => event.preventDefault()}
      className="cm-heatmap-map custom-scrollbar relative min-w-0 max-w-full select-none bg-slate-950 outline-none"
      style={{ width: '100%', height, overflow: 'hidden', userSelect: 'none', WebkitUserSelect: 'none', contain: 'paint' }}
    >
      <div
        ref={surfaceRef}
        className="relative"
        style={{
          width,
          height,
          transform: `matrix(${zoom}, 0, 0, ${zoom}, 0, 0)`,
          transformOrigin: 'top left',
          willChange: 'transform',
        }}
      >
        <div
          className="relative"
          style={{
            width,
            height,
            transform: visualScale === 1 ? undefined : `scale(${visualScale})`,
            transformOrigin: 'top left',
          }}
        >
          <CategoryTiles parents={parents} hoveredCategoryId={hoveredCategoryId} />
          <LeafTiles
            leafEntries={leafEntries}
            lodUnlocked={lodUnlocked}
            initialScale={settledScale}
            marketSession={marketSession}
          />
          {pinnedCategoryNode && (
            <div
              data-hm-pinned-overlay="category"
              data-hm-active-id={hoveredCategoryId || undefined}
              aria-hidden="true"
              className="cm-hm-hover-overlay cm-hm-hover-overlay--category"
              style={{
                opacity: 1,
                transform: `translate3d(${pinnedCategoryNode.x0}px, ${pinnedCategoryNode.y0}px, 0)`,
                width: Math.max(0, pinnedCategoryNode.x1 - pinnedCategoryNode.x0),
                height: Math.max(0, pinnedCategoryNode.y1 - pinnedCategoryNode.y0),
              }}
            />
          )}
          <div
            ref={categoryOverlayRef}
            data-hm-hover-overlay="category"
            aria-hidden="true"
            className="cm-hm-hover-overlay cm-hm-hover-overlay--category"
          />
          <div
            ref={leafOverlayRef}
            data-hm-hover-overlay="leaf"
            aria-hidden="true"
            className="cm-hm-hover-overlay cm-hm-hover-overlay--leaf"
          />
        </div>
      </div>
    </div>
  );
});

export default HeatmapTreemap;
