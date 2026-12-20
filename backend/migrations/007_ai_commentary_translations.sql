-- Migration 007: Add nullable translations_json to ai_commentaries
-- Stores optional worker-generated localized commentary and Cuprum dialogue
-- payloads (e.g. {"tr": {"headline": ..., "synthesis": ..., "risks": [...],
-- "opportunities": [...], "bias_warning": ..., "cuprum_daily": {...}}}) so
-- snapshot-only API reads serve EN/TR with zero inline LLM calls.

ALTER TABLE ai_commentaries
ADD COLUMN IF NOT EXISTS translations_json TEXT;
