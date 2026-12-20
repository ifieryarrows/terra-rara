# Terra Rara · Operations, CI/CD & Security

[← Back to README](../README.md) · [Model Architecture](model-architecture.md) · [API Reference](api-reference.md)

Operational runbook covering environment configuration, LLM fallback routing, GitHub Actions schedules, Supabase PostgreSQL connection pooling, troubleshooting, security hardening, and repository layout.

---

## 1. Environment Variables

Copy `env.example` to `backend/.env` for local runs (`docker-compose.yml` also reads root `.env` for `${HF_TOKEN}` substitution). Production secrets live in Hugging Face Space Secrets, GitHub Actions Secrets, and Vercel Environment Variables.

| Variable | Required | Default | Purpose |
| --- | :---: | --- | --- |
| `DATABASE_URL` | **Yes** | — | PostgreSQL URI (Supabase pooler `:6543` or direct `:5432`) |
| `PIPELINE_TRIGGER_SECRET` | **Yes** | — | 32+ char bearer secret for `POST /api/pipeline/trigger` & run status |
| `HF_TOKEN` | Prod | — | Hugging Face Hub token for checkpoint upload/download (`ifieryarrows/copper-mind-tft`) |
| `REDIS_URL` | Worker | `redis://localhost:6379/0` | Redis broker for `arq` background queue |
| `MODEL_DIR` | No | `/data/models` | Local model artifact root |
| `FRED_API_KEY` | No | — | FRED macro series (real yields, breakevens, NFCI, liquidity; OECD CLI uses free SDMX API first) |
| `NASDAQ_DATA_LINK_API_KEY` | No | — | Optional Nasdaq Data Link key for LME data fallback |
| `IFM_API_KEY` | No | — | Primary reasoning LLM key (`IFM K2-Horizon-375B-A23B`) |
| `IFM_MODEL` | No | `IFM/K2-Horizon-375B-A23B` | IFM model identifier |
| `IFM_BASE_URL` | No | `https://api.ifm.ai/v1` | IFM OpenAI-compatible base URL |
| `IFM_TIMEOUT_SECONDS` | No | `75.0` | Request timeout for commentary/dialogue calls |
| `IFM_REASONING_EFFORT` | No | `low` | Reasoning budget (`low`, `medium`, `high`) |
| `OPENROUTER_API_KEY` | No | — | Secondary LLM key (sentiment scoring + commentary fallback) |
| `OPENROUTER_API_KEY_BACKUP` | No | — | Optional second key tried after HTTP `429`/`402` |
| `OPENROUTER_MODEL` | No | `nvidia/nemotron-3.5-super-vl:free` | Default OpenRouter model |
| `OPENROUTER_MODEL_SCORING_FAST` | No | `nvidia/nemotron-3.5-lightning:free` | Fast batch sentiment scoring role |
| `OPENROUTER_MODEL_SCORING_RELIABLE` | No | `nvidia/nemotron-3.5-super-vl:free` | Escalation repair & reliable scoring role |
| `OPENROUTER_MODEL_COMMENTARY` | No | `nvidia/nemotron-3.5-super-vl:free` | Commentary fallback role |
| `OPENROUTER_FALLBACK_MODELS` | No | `nvidia/nemotron-3.5-super-vl:free` | Comma-separated fallback chain |
| `OPENROUTER_RPM` | No | `12` | Soft throttle target |
| `OPENROUTER_MAX_RETRIES` | No | `1` | Bounded retries for `408`/`429`/`5xx`/network errors |
| `OPENROUTER_TIMEOUT_SECONDS` | No | `45.0` | Per-call timeout |
| `OPENROUTER_CHAIN_DEADLINE_SECONDS` | No | `120.0` | Total batch deadline |
| `TWELVEDATA_API_KEY` | No | — | Backup live price quote provider |
| `NEWSAPI_KEY` | No | — | Optional NewsAPI key (Google News RSS works without it) |
| `YFINANCE_SYMBOLS` | No | 14 dashboard symbols | Comma-separated display-only ticker list |
| `SYMBOL_SET` | No | `active` | `active` \| `champion` \| `challenger` |
| `LOOKBACK_DAYS` | No | `1825` | 5-year price history window |
| `VITE_LOGO_DEV_PUBLISHABLE_KEY` | No | — | Frontend-only publishable browser token for heatmap logos |
| `SCHEDULER_ENABLED` | No | `false` | **Deprecated** — scheduling runs externally via GitHub Actions |

---

## 2. LLM Sentiment & Commentary Routing (Fail-Open)

All upstream LLM calls degrade gracefully without breaking the pipeline:

1. **Commentary & Cuprum Dialogue:**
   - Tier 1: **IFM `K2-Horizon-375B-A23B`** (primary institutional reasoning + daily `cuprum_daily` dialogue).
   - Tier 2: **OpenRouter** (`OPENROUTER_API_KEY`, escalating to `OPENROUTER_API_KEY_BACKUP` on `429`/`402`, rotating configured models).
   - Tier 3: **Deterministic Rule Fallback** (guarantees valid response when upstream quotas expire).
2. **News Sentiment Scoring:** Multi-tier OpenRouter fast → reliable models with local **FinBERT** fallback. `daily-pipeline.yml` treats `quality_state = "degraded"` as a warning rather than a hard failure.

> [!NOTE]
> OpenRouter's free-tier daily quota applies across free models per account. Failed/fallback requests can consume quota. Keys are never logged.

---

## 3. GitHub Actions CI/CD & Cron Schedules

All schedules verified directly from `.github/workflows/`:

| Workflow | Schedule / Trigger | Purpose |
| --- | --- | --- |
| `daily-pipeline.yml` | **Tue–Sat `01:37 UTC`** | Triggers `POST /api/pipeline/trigger` (off the `00:00–00:15 UTC` cron spike, after Mon–Fri US settlement & OpenRouter UTC reset) |
| `screener-schedule.yml` | **Sun `18:00 UTC`** | Rolling correlation/lead-lag screener; commits `challenger.json` only on canonical ticker-set changes & dispatches `backtest.yml` |
| `long-term-audit.yml` | **Sun `19:30 UTC`** | Purged walk-forward audit for `20D / 60D / 120D` structural engine against 3-tier Quality Gate v2 |
| `tft-training.yml` | **Sun `21:00 UTC`** | Weekly 5D retrain using fixed `known_good` defaults (`run_hyperopt="false"` by default; manual/monthly Optuna 30-trial opt-in) + Quality Gate + HF Hub promotion |
| `tests.yml` | Push / PR | Offline backend pytest (`-m "not online"`), frontend Vitest, ESLint (0 warnings), build + prerender, bundle budgets |
| `hf-sync.yml` | After `tests.yml` passes (or manual) | Mirrors `backend/` to HF Space `ifieryarrows/copper-mind` |
| `backtest.yml` | `workflow_dispatch` / screener | Champion vs. Challenger walk-forward comparison |
| `tft-deterministic-validation.yml` | `workflow_dispatch` | Replayable immutable `feature_snapshot.pkl` verification (`SHA-256` checked) |
| `tft-realtime-benchmark-audit.yml` | `workflow_dispatch` | 7-shard real-time cutoff & 8-fold benchmark audit matrix |

Routine daily/Sunday XGBoost retraining is retired. Promoting `challenger.json` to `active.json` remains manual.

---

## 4. Pipeline Monitoring (`pipeline_run_metrics`)

```sql
SELECT run_id, run_started_at, duration_seconds,
       symbols_failed, status, quality_state,
       news_raw_inserted, articles_scored_v2,
       llm_success_count, operational_fallback_count, policy_fallback_count
FROM pipeline_run_metrics
ORDER BY run_started_at DESC
LIMIT 10;
```

- `status`: `queued`, `running`, `success`, `failed`
- `quality_state`: `ok`, `stale`, `degraded`, `failed`

---

## 5. Database & Supabase Security Hardening

### 5.1 Driver Normalization & Pooler Safety (`backend/app/db.py`)

- Normalizes legacy `postgres://` and driver-unspecified `postgresql://` URIs dynamically to the installed driver (`postgresql+psycopg://` or `postgresql+psycopg2://`).
- **Transaction-mode poolers** (`:6543`, `pooler.supabase.com`, `pgbouncer`) with `psycopg` v3 automatically pass `connect_args={"prepare_threshold": None}` to prevent `DuplicatePreparedStatement` / `InvalidSqlStatementName`.
- **Direct / session-mode connections** (`:5432`) keep server-side prepared statements enabled.

### 5.2 Migrations (`backend/migrations/`)

1. `001_add_news_raw_processed.sql`
2. `002_sentiment_v2.sql`
3. `003_weekly_tft_market_date.sql`
4. `004_tft_quality_gate_passed.sql`
5. `005_long_term_outlook_snapshots.sql`
6. `006_supabase_security_hardening.sql` — enables RLS on all `public` tables, locks `refresh_daily_sentiments` with immutable `search_path = ''`, revokes PostgREST `anon` / `authenticated` grants, and sets safe `DEFAULT PRIVILEGES` (Terra Rara accesses Postgres exclusively via FastAPI/`arq`).

### 5.3 Core Database Tables (20 ORM Tables)

`price_bars`, `lme_warehouse_data`, `news_articles`, `news_raw`, `news_processed`, `news_sentiments`, `news_sentiments_v2`, `daily_sentiments`, `daily_sentiments_v2`, `news_embeddings`, `analysis_snapshots`, `tft_prediction_snapshots`, `long_term_outlook_snapshots`, `ai_commentaries`, `model_metadata`, `model_artifacts`, `tft_model_metadata`, `heatmap_cache`, `backtest_reports`, `pipeline_run_metrics`.

---

## 6. Security Controls

- **Credential masking:** Database passwords (`***:***`) and upstream API keys are scrubbed from `httpx` and error logs.
- **Privileged trigger endpoint:** `POST /api/pipeline/trigger` enforces `Authorization: Bearer <PIPELINE_TRIGGER_SECRET>` and an advisory lock (`409 Conflict` when already executing).
- **Recommended edge controls:** Rate-limit triggers (`5–10 req/min`), alert on `401` spikes, rotate `PIPELINE_TRIGGER_SECRET` immediately if exposed, and never commit `.env` or secret files.

---

## 7. Troubleshooting

| Symptom | Likely Cause | Resolution |
| --- | --- | --- |
| `DuplicatePreparedStatement` / driver import error | Pooler prepared statement collision or missing driver | Use `psycopg[binary]` or `psycopg2-binary`; `app/db.py` auto-disables prepared statements on `:6543` / `pooler.supabase.com` |
| `LLM sentiment failed, using FinBERT fallback` | Missing/exhausted `OPENROUTER_API_KEY` | Verify primary + optional `OPENROUTER_API_KEY_BACKUP`; pipeline continues safely via FinBERT |
| `/api/analysis/tft/HG=F` unavailable | No quality-gate-passed checkpoint locally or on Hub | Train with `py -3 -m deep_learning.training.trainer --symbol HG=F` and confirm `HF_TOKEN` |
| `/api/explain/HG=F` returns `404` | Snapshot missing, stale, or optional explanation failed open | Wait for next worker run or trigger pipeline manually; `/api/explain` never runs inline inference |
| Near-zero 5D medians (`\|pred\| < 0.05%`) | Collapsed drift reg or overfitted hyperopt artifact | Use default `config.py` (`output_head_lr_mult=0.35`, `lambda_drift_prior=1.25`, `lambda_directional=0.12`, `mrmr_top_k=5`, `Chronos-2 w=0.25`); do **not** apply artificial multipliers |
| Frontend cannot reach local API | Backend offline or CORS mismatch | Ensure API runs at `:8000` (Vite proxies `/api` → `http://localhost:8000`) |

---

## 8. Repository Structure

```text
terra-rara/
├── backend/
│   ├── app/                  # FastAPI snapshot-only API, long_term_routes, Quality Gate v2, ORM, DB, LLM clients
│   ├── adapters/             # Redis queue & distributed lock adapters
│   ├── worker/               # arq worker entrypoint & daily pipeline orchestration
│   ├── deep_learning/        # 5D TFT-ASRO, losses, RSS quantiles, Hub sync, hybrid, Chronos-2,
│   │                         #   EWMA-0.94/HAR-YZ-Rough, Tactical 5D v8, Asymmetric Split CQR, physical_feeds
│   ├── long_term/            # 20D/60D/120D TabM + LightGBM + Ridge/Theta structural engine
│   ├── screener/             # Universe Builder & correlation/lead-lag Feature Screener
│   ├── backtest/             # Walk-forward & champion/challenger backtesting
│   ├── pipelines/            # Reproducible news ingestion, dedup, processing & cutoff logic
│   ├── migrations/           # SQL migrations 001–006 (incl. long-term & RLS hardening)
│   ├── config/symbol_sets/   # active.json, champion.json, challenger.json
│   └── tests/                # 96 pytest files (50 root, 37 deep_learning, 9 screener)
├── frontend/
│   ├── src/
│   │   ├── pages/            # Overview (/dashboard), Models, Validation, System
│   │   ├── features/         # Landing, Forecast, Heatmap, News, Cuprum slices
│   │   ├── design/           # Design tokens, typography, motion & scroll helpers
│   │   └── components/       # UI primitives, charts & error boundaries
│   └── scripts/              # Prerender & CI bundle budget checks (190/15/300 KB gzip)
├── docs/
│   ├── assets/               # Architecture diagrams (PNG) & benchmark charts (PNG)
│   ├── design/               # frontend-engineering-guide.md
│   ├── reports/              # Empirical audits & postmortems
│   ├── model-architecture.md # Technical model & calibration spec
│   ├── api-reference.md      # Complete REST API reference
│   └── operations-and-security.md # Env vars, CI schedules, DB & security
├── .github/workflows/        # 9 workflows (CI, HF sync, daily cron, screener, LT audit, 5D train, replays)
├── docker-compose.yml
└── env.example
```
