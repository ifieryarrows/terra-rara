import type { ReactNode } from 'react';

const QUANT_METRIC_RE =
  /(%[+-]?\d+(?:[.,]\d+)?|[+-]?\d+(?:[.,]\d+)?%|\$\d+(?:[.,]\d+)?|[+-]?\d+(?:[.,]\d+)?×|\b\d+(?:[.,]\d+)?\s*(?:kt|mt|bps)\b)/gi;

/** Highlight quantified percentages, prices, multiples, and copper units with pure React nodes. */
export function highlightQuantMetrics(text: string): ReactNode {
  const parts = text.split(QUANT_METRIC_RE);
  if (parts.length <= 1) return text;
  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <strong key={idx} className="cm-quant-num cm-radar-num cm-tabular">
        {part}
      </strong>
    ) : (
      part
    ),
  );
}
