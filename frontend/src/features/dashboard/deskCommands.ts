export const DESK_COMMAND_EVENT = 'cm:desk-command';

export type DeskTabKey = 'desk' | 'macro' | 'news' | 'map';

export type DeskCommandDetail =
  | { type: 'tab'; value: DeskTabKey }
  | { type: 'lens'; value: string }
  | { type: 'window'; value: 30 | 90 | 180 }
  | { type: 'chart-data' }
  | { type: 'refresh' };

export function dispatchDeskCommand(detail: DeskCommandDetail): void {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent<DeskCommandDetail>(DESK_COMMAND_EVENT, { detail }));
}
