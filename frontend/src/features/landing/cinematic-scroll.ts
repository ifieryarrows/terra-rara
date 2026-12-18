/**
 * Gesture scene stepper for the pinned cinematic story.
 *
 * One wheel gesture or key press advances at most one narrative rest point, so
 * fast input can no longer skip a scene. Each step uses the browser's native
 * smooth scroll; input that arrives while a step is gliding — or that is part
 * of the same momentum burst — is swallowed, never queued. At the story bounds
 * the stepper releases input back to native scrolling, and zoom gestures,
 * horizontal scrolls, modified keys and focused controls always pass through.
 * There is no rAF loop; the lock ends on `scrollend` with a timeout fallback.
 */

export const CINEMATIC_STEP_LOCK_MS = 900;
const WHEEL_GESTURE_GAP_MS = 260;
const REST_MATCH_EPSILON_PX = 4;

type NavigatorWithUAData = Pick<Navigator, 'platform' | 'userAgent'> & {
  userAgentData?: { platform?: string };
};

/** Detect macOS desktop browsers so Windows/Linux wheel stepping stays unchanged. */
export function isMacPlatform(
  nav: NavigatorWithUAData | undefined = typeof navigator !== 'undefined' ? (navigator as NavigatorWithUAData) : undefined,
): boolean {
  if (!nav) return false;
  const uaPlatform = nav.userAgentData?.platform;
  if (typeof uaPlatform === 'string' && uaPlatform.length > 0) {
    return /mac/i.test(uaPlatform);
  }
  const platform = nav.platform ?? '';
  if (/^Mac/i.test(platform)) return true;
  const ua = nav.userAgent ?? '';
  return /\bMacintosh\b|\bMac OS X\b/i.test(ua) && !/\biPhone\b|\biPad\b|\biPod\b/i.test(ua);
}

/**
 * Reading rest points as story progress (0 = hero rest, 1 = story end).
 *
 * Every scroll-linked stage meant to be read gets its own stop, so one gesture
 * lands on a settled state instead of a mid-transition frame: the market frame
 * assembling (.24 → .30, where the last tile lands), the four news sequence
 * layers (.43 headline, .48 entities, .52 signal read, .57 two reads), the
 * forecast draw and its range band (.66 → .69), the intact center Venus flyby
 * stage (.79, before dissolution begins across .795 → .86), the interactive 3D
 * Milky Way observatory stage (.86), and the outro (.97).
 */
export const CINEMATIC_RESTS = [0, .24, .30, .43, .48, .52, .57, .66, .69, .79, .86, .97] as const;

export type CinematicSceneGeometry = {
  /** Story section top in document coordinates. */
  top: number;
  /** Scrollable length: section height minus viewport height. */
  length: number;
  /** Optional cached maximum document scrollTop to avoid reading scrollHeight in wheel handlers. */
  maxScrollTop?: number;
};

export type CinematicSceneStepper = {
  /** Returns true when the event was consumed by the story pacing. */
  handleWheel(event: WheelEvent): boolean;
  handleKeyDown(event: KeyboardEvent): boolean;
  dispose(): void;
};

function maxScrollTop(): number {
  const scrollable = document.scrollingElement ?? document.documentElement;
  return Math.max(0, scrollable.scrollHeight - window.innerHeight);
}

const STEP_KEY_DIRECTION: Record<string, 1 | -1 | undefined> = {
  ArrowDown: 1, PageDown: 1, ' ': 1,
  ArrowUp: -1, PageUp: -1,
};

export type CinematicStepperPhase = 'idle' | 'gliding' | 'burst_cooldown';

export interface CinematicStepperState {
  phase: CinematicStepperPhase;
  lastWheelAt: number;
}

export function createCinematicSceneStepper(options: {
  getGeometry: () => CinematicSceneGeometry | null;
  scrollTo?: (top: number) => void;
  lockTimeoutMs?: number;
}): CinematicSceneStepper {
  const scrollTo = options.scrollTo ?? ((top: number) => window.scrollTo({ top, behavior: 'smooth' }));
  const lockTimeoutMs = options.lockTimeoutMs ?? CINEMATIC_STEP_LOCK_MS;
  const state: CinematicStepperState = {
    phase: 'idle',
    lastWheelAt: 0,
  };
  let releaseTimer = 0;

  const release = () => {
    if (state.phase === 'gliding') {
      state.phase = state.lastWheelAt > 0 ? 'burst_cooldown' : 'idle';
    }
    if (releaseTimer) { window.clearTimeout(releaseTimer); releaseTimer = 0; }
  };
  window.addEventListener('scrollend', release);

  const findTarget = (direction: 1 | -1): number | null => {
    const geometry = options.getGeometry();
    if (!geometry) return null;
    const bound = geometry.maxScrollTop ?? maxScrollTop();
    const current = window.scrollY;
    const positions = CINEMATIC_RESTS.map(progress =>
      Math.round(Math.min(bound, Math.max(0, geometry.top + progress * geometry.length))),
    );
    if (direction > 0) return positions.find(position => position > current + REST_MATCH_EPSILON_PX) ?? null;
    const lastIndex = positions.length - 1;
    if (lastIndex >= 1 && current >= positions[lastIndex] - REST_MATCH_EPSILON_PX) {
      return positions[lastIndex - 1] < current - REST_MATCH_EPSILON_PX ? positions[lastIndex - 1] : null;
    }
    for (let index = lastIndex; index >= 0; index -= 1) {
      if (positions[index] < current - REST_MATCH_EPSILON_PX) return positions[index];
    }
    return null;
  };

  const step = (direction: 1 | -1): boolean => {
    const target = findTarget(direction);
    if (target === null) return false;
    state.phase = 'gliding';
    if (releaseTimer) window.clearTimeout(releaseTimer);
    releaseTimer = window.setTimeout(release, lockTimeoutMs);
    scrollTo(target);
    return true;
  };

  const handleWheel = (event: WheelEvent): boolean => {
    if (!event.cancelable || event.defaultPrevented || event.ctrlKey) return false;
    if (event.deltaY === 0 || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return false;
    const now = Date.now();
    if (state.phase === 'gliding') {
      state.lastWheelAt = now;
      event.preventDefault();
      return true;
    }
    const direction: 1 | -1 = event.deltaY > 0 ? 1 : -1;
    if (state.phase === 'burst_cooldown' && now - state.lastWheelAt < WHEEL_GESTURE_GAP_MS && findTarget(direction) !== null) {
      state.lastWheelAt = now;
      event.preventDefault();
      return true;
    }
    if (!step(direction)) {
      state.phase = 'idle';
      state.lastWheelAt = 0;
      return false;
    }
    state.lastWheelAt = now;
    event.preventDefault();
    return true;
  };

  const handleKeyDown = (event: KeyboardEvent): boolean => {
    if (!event.cancelable || event.defaultPrevented || event.altKey || event.metaKey || event.ctrlKey) return false;
    if (event.shiftKey && event.key.startsWith('Arrow')) return false; // keep native selection shortcuts
    let direction = STEP_KEY_DIRECTION[event.key];
    if (event.key === ' ' && event.shiftKey) direction = -1;
    if (!direction) return false;
    const focused = document.activeElement;
    if (focused instanceof HTMLElement && (focused.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON|A|SUMMARY)$/.test(focused.tagName))) return false;
    if ((state.phase === 'gliding' || event.repeat) && findTarget(direction) !== null) {
      event.preventDefault();
      return true;
    }
    if (!step(direction)) return false;
    event.preventDefault();
    return true;
  };

  return {
    handleWheel,
    handleKeyDown,
    dispose() {
      window.removeEventListener('scrollend', release);
      if (releaseTimer) window.clearTimeout(releaseTimer);
      releaseTimer = 0;
      state.phase = 'idle';
      state.lastWheelAt = 0;
    },
  };
}
