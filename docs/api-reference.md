# Terra Rara · REST API Reference

[← Back to README](../README.md) · [Model Architecture](model-architecture.md) · [Operations & Security](operations-and-security.md)

Interactive Swagger docs: [ifieryarrows-copper-mind.hf.space/api/docs](https://ifieryarrows-copper-mind.hf.space/api/docs) · OpenAPI schema: `/api/openapi.json` · ReDoc: `/api/redoc`

> [!IMPORTANT]
> **Snapshot-Only Contract:** Every read endpoint in `backend/app/main.py` and `backend/app/long_term_routes.py` serves persisted database snapshots or short-TTL caches. Live `yfinance` feature builds, model inference, and training never run inline inside HTTP request handlers — they execute asynchronously in the `arq` worker (`backend/worker/runner.py`).

---

## 1. Endpoint Directory

### Forecasting & Explainability

| Method | Path | Purpose | Notes |
| :---: | --- | --- | --- |
| `GET` | `/api/analysis/tft/{symbol}` | Primary **5D cumulative** `TFT-ASRO + Chronos-2 + Tactical 5D v8 + Asymmetric Split CQR` forecast | Filters `quality_gate_passed = true`; 5-min cache |
| `GET` | `/api/outlook/long-term/{symbol}` | **20D / 60D / 120D** structural macro & physical outlook snapshot | `long_term_routes.py`; never runs inline training |
| `GET` | `/api/explain/{symbol}` | Stored pre-calibration **5D model-focus explanation** (`explain_json`, schema v1) | Snapshot-only; VSN weights + encoder attention (not causality); `404` if missing/stale |
| `GET` | `/api/models/tft/summary` | Active TFT metadata, Quality Gate report & `variable_importance` (`vsn_encoder` or `mrmr`) | Reads only `quality_gate_passed = true` row |
| `GET` | `/api/models/tft/backtest/latest` | Latest `TFTBacktestRunner` walk-forward report | Stored in `backtest_reports` |
| `GET` | `/api/analysis` | **Legacy read-only** XGBoost `T+1` diagnostic snapshot | Routine XGBoost retrains retired |
| `GET` | `/api/analysis/consensus` | **Legacy read-only** blended consensus endpoint | Backward-compatibility only |

### Market Data, Heatmap & Commentary

| Method | Path | Purpose | Notes |
| :---: | --- | --- | --- |
| `GET` | `/api/live-price` | Canonical copper futures (`HG=F`) price quote | Live display quote |
| `GET` | `/api/market-prices` | Real-time/15-min delayed quotes for the 14 dashboard symbols | Configured via `YFINANCE_SYMBOLS` |
| `GET` | `/api/market-heatmap` | Hierarchical S&P/Finviz-style treemap (performance, sparklines, weights) | Cached 15 min in `heatmap_cache` |
| `GET` | `/api/market-heatmap/context` | Cached news context for a heatmap `category_id` | Query param: `category_id` (`4–64` chars) |
| `GET` | `/api/history` | 180-day historical price and daily sentiment series | Used by Overview chart |
| `GET` | `/api/commentary` | Institutional AI market commentary + dynamic **Cuprum** daily dialogue | Multi-tier IFM K2 → OpenRouter → rule fallback |

### News Intelligence & Catalyst Radar

| Method | Path | Purpose | Notes |
| :---: | --- | --- | --- |
| `GET` | `/api/news/catalysts` | Multi-source **0–72h exogenous copper catalyst radar** (`CatalystRadarResponse`) | Post-model event/shock detection |
| `GET` | `/api/news` | Paginated processed news feed with relevance, polarity & LLM reasoning | Query params: `limit`, filters |
| `GET` | `/api/news/stats` | Aggregate metrics for the News Intelligence sidebar header | Counts, polarity breakdown |
| `GET` | `/api/news/{processed_id}` | Full article detail and sentiment annotations | Single processed record |
| `GET` | `/api/sentiment/summary` | Stable DB-backed daily sentiment summary | No LLM calls on hot path |

### Operations & System

| Method | Path | Purpose | Auth |
| :---: | --- | --- | :---: |
| `GET` | `/api/health` | Service health & database connectivity check | Public |
| `POST` | `/api/pipeline/trigger` | Enqueue async pipeline job to Redis (`arq`) | `Bearer <PIPELINE_TRIGGER_SECRET>` |
| `GET` | `/api/pipeline/runs/{run_id}` | Terminal-aware pipeline execution status (`pipeline_run_metrics`) | `Bearer <PIPELINE_TRIGGER_SECRET>` |

Utility redirects/routes (`include_in_schema=False`): `/`, `/api`, `/robots.txt`.

---

## 2. Quick `curl` Examples

```bash
BASE="https://ifieryarrows-copper-mind.hf.space"

# Primary 5D probabilistic forecast
curl "$BASE/api/analysis/tft/HG=F"

# Long-term 20D / 60D / 120D structural outlook
curl "$BASE/api/outlook/long-term/HG=F"

# Pre-calibration VSN & attention focus payload
curl "$BASE/api/explain/HG=F"

# 0-72h exogenous copper catalyst radar
curl "$BASE/api/news/catalysts"

# Latest TFT walk-forward backtest report
curl "$BASE/api/models/tft/backtest/latest"

# AI commentary & Cuprum companion dialogue
curl "$BASE/api/commentary"

# Trigger async pipeline (requires bearer secret)
curl -X POST "$BASE/api/pipeline/trigger?train_model=false&trigger_source=manual" \
  -H "Authorization: Bearer $PIPELINE_TRIGGER_SECRET"

# Poll run status
curl "$BASE/api/pipeline/runs/<run_id>" \
  -H "Authorization: Bearer $PIPELINE_TRIGGER_SECRET"
```

---

## 3. Key Payload Schemas

### `GET /api/analysis/tft/{symbol}`

```json
{
  "symbol": "HG=F",
  "direction": "BULLISH",
  "risk_level": "MEDIUM",
  "weekly_trend": "BULLISH",
  "prediction": {
    "predicted_return_median": 0.0035,
    "predicted_return_q10": -0.0080,
    "predicted_return_q90": 0.0150,
    "predicted_price_median": 4.2650,
    "volatility_estimate": 0.0115,
    "daily_forecasts": [
      { "day": 1, "return_median": 0.0007, "return_q10": -0.0036, "return_q90": 0.0050 }
    ]
  },
  "model_metadata": {
    "trained_at": "2026-12-13T21:30:00Z",
    "metrics": {
      "weekly_directional_accuracy": 0.542,
      "weekly_sharpe_ratio_hac": 0.351,
      "weekly_mae_vs_naive_zero": 0.9944
    }
  }
}
```

*(Field values illustrative; exact live shapes include Tactical 5D v8 scenario outputs and stress-regime metadata when present on the active checkpoint.)*

### `GET /api/outlook/long-term/{symbol}`

Returns `LongTermOutlookResponse`:
- `status`: `"ok"` or `"unavailable"`
- `symbol`: canonical ticker (default `HG=F`)
- `source`: `"snapshot"` or `"unavailable"`
- `available_horizons`: `["20D", "60D", "120D"]`, `default_horizon`: `"60D"`
- `horizons`: per-horizon quantiles (`q10`–`q90`), 3-class probabilities, stance/rating, target zone & invalidation, `ensemble_components`, `key_drivers`, and macro scorecard
- `validation`: latest purged walk-forward + Quality Gate v2 diagnostics

### `GET /api/explain/{symbol}`

Snapshot-only payload (`schema_version: 1`) computed by the worker at Stage 5.5:
- Raw VSN variable-selection weights split into encoder (top 25 with human labels & categories; top 5 include trailing `recent` value change), decoder, and static groups.
- Encoder-window attention distribution at `attention.step.horizon_index` (default `t+1`).
- Checkpoint identity (`checkpoint`, `trained_at`), feature-layout hashes, reference price date, and explicit non-causality disclaimer.
- Returns `404` when no snapshot exists, when a newer quality-gate-passed model or `PriceBar` makes the snapshot stale, or when optional explanation generation failed open.

### `GET /api/commentary`

Returns institutional stance, narrative `sections` (`synthesis`, `risks`, `opportunities`, `bias_warning`), `generation_mode` (`ifm_k2`, OpenRouter fallback, or deterministic fallback), and `companion_state` driving the interactive Cuprum avatar (`mood`, `energy`, `confidence_band`, `xai_highlights`, `cuprum_daily.{greeting,drivers_reply,outlook_reply}`).

---

## 4. `POST /api/pipeline/trigger` Responses

| HTTP Status | Condition |
| :---: | --- |
| `200 OK` | Job enqueued (`{"run_id": "...", "enqueued": true}`) |
| `401 Unauthorized` | Missing or invalid `Authorization: Bearer <PIPELINE_TRIGGER_SECRET>` |
| `409 Conflict` | Pipeline already running (advisory lock engaged) |
| `503 Service Unavailable` | Redis queue unavailable |

Query parameters: `train_model` (`bool`, default `false` — legacy flag) and `trigger_source` (`api`, `cron`, `manual`, `github-actions`).
