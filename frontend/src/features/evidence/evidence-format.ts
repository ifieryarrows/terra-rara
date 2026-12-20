export type EvidenceTone = 'good' | 'bad' | 'warn' | 'neutral' | 'copper' | 'forecast';

export const isFiniteNum = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

export const clamp01 = (v: number): number => Math.max(0, Math.min(1, v));

export const fmtPct = (v: unknown, digits = 2): string =>
  isFiniteNum(v) ? `${(v * 100).toFixed(digits)}%` : '—';

export const fmtSignedPct = (v: unknown, digits = 2): string => {
  if (!isFiniteNum(v)) return '—';
  const pct = v * 100;
  if (Math.abs(pct) < 10 ** -(digits + 1)) return `${(0).toFixed(digits)}%`;
  return `${pct > 0 ? '+' : ''}${pct.toFixed(digits)}%`;
};

export const fmtNum = (v: unknown, digits = 4): string =>
  isFiniteNum(v) ? v.toFixed(digits) : '—';

export const fmtSignedNum = (v: unknown, digits = 4): string => {
  if (!isFiniteNum(v)) return '—';
  if (Math.abs(v) < 10 ** -(digits + 1)) return (0).toFixed(digits);
  return `${v > 0 ? '+' : ''}${v.toFixed(digits)}`;
};

export const fmtInt = (v: unknown): string =>
  isFiniteNum(v) ? Math.trunc(v).toLocaleString('en-US') : '—';

export const fmtSeconds = (s: unknown): string => {
  if (!isFiniteNum(s) || s < 0) return '—';
  const whole = Math.floor(s);
  if (whole < 60) return `${whole}s`;
  if (whole < 3600) return `${Math.floor(whole / 60)}m ${whole % 60}s`;
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  return `${h}h ${m}m`;
};

export const fmtTimestamp = (v?: string | null): string => {
  if (!v) return '—';
  const parsed = new Date(v);
  if (Number.isNaN(parsed.getTime())) return '—';
  return parsed.toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' });
};

export const fmtTimestampUtc = (v?: string | null): string => {
  if (!v) return '—';
  const parsed = new Date(v);
  if (Number.isNaN(parsed.getTime())) return '—';
  const iso = parsed.toISOString();
  return `${iso.slice(0, 10)} ${iso.slice(11, 16)} UTC`;
};

export const fmtIsoDate = (v?: string | null): string => {
  if (!v) return '—';
  const trimmed = v.trim();
  if (!trimmed) return '—';
  return trimmed.slice(0, 10);
};

export const fileBasename = (path?: string | null): string | null => {
  if (!path) return null;
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : path;
};

export const importanceMethodMeta = (method?: string | null): { label: string; description: string } => {
  if (method === 'vsn_encoder') {
    return {
      label: 'VSN Encoder',
      description: 'Averaged Variable Selection Network encoder weights across validation steps.',
    };
  }
  if (method === 'mrmr') {
    return {
      label: 'MRMR Score',
      description: 'Training-partition hybrid Spearman + Mutual Information relevance score.',
    };
  }
  return {
    label: 'Published',
    description: 'Relative feature weights reported by the active checkpoint metadata.',
  };
};

export const LONG_TERM_HORIZON_ORDER = ['20D', '60D', '120D'] as const;

export const horizonWeeksText = (horizonKey: string): string => {
  if (horizonKey === '20D') return '4w';
  if (horizonKey === '60D') return '12w';
  if (horizonKey === '120D') return '26w';
  return horizonKey;
};

export const horizonAnnualisationText = (horizonKey: string): string => {
  if (horizonKey === '20D') return '√12';
  if (horizonKey === '60D') return '√4';
  if (horizonKey === '120D') return '√2';
  return '';
};

export const orderHorizons = (keys: readonly string[]): string[] => {
  const rank = (k: string) => {
    const idx = LONG_TERM_HORIZON_ORDER.indexOf(k as (typeof LONG_TERM_HORIZON_ORDER)[number]);
    return idx === -1 ? 99 : idx;
  };
  return [...new Set(keys)].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
};
