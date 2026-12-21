import type { Locale } from '../../i18n/translations';
import type { NewsItem } from '../../types';

export interface LocalizedNewsCopy {
  title: string;
  description: string | null;
  reasoning: string | null;
}

function nonEmpty(value: string | null | undefined): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

/** Resolve locale-aware news display text with strict per-field English fallback. */
export function resolveLocalizedNews(item: NewsItem, locale: Locale): LocalizedNewsCopy {
  const fallbackTitle = item.title;
  const fallbackDescription = item.description ?? null;
  const fallbackReasoning = nonEmpty(item.sentiment?.reasoning);

  if (locale !== 'tr') {
    return {
      title: fallbackTitle,
      description: fallbackDescription,
      reasoning: fallbackReasoning,
    };
  }

  const tr = item.translations?.tr;
  return {
    title: nonEmpty(tr?.title) ?? fallbackTitle,
    description: nonEmpty(tr?.description) ?? fallbackDescription,
    reasoning: nonEmpty(tr?.reasoning) ?? fallbackReasoning,
  };
}
