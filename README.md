<div align="center">

<a href="https://terra-rara.vercel.app">
  <img src="frontend/public/brand/terra-rara-social.png" alt="Terra Rara — CopperMind COMEX Copper Forecasting Platform" width="100%" />
</a>

<h1>Terra Rara · CopperMind</h1>

<p>
  <strong>Multi-horizon COMEX copper futures (<code>HG=F</code>) forecasting &amp; market intelligence platform</strong><br />
  3-Seed TFT-ASRO + Chronos-2 · Tactical 5D v8 · Structural 20D/60D/120D · Asymmetric Split CQR · Catalyst Radar
</p>

<p>
  <a href="https://terra-rara.vercel.app"><img src="https://img.shields.io/badge/Live_Demo-terra--rara.vercel.app-0969da?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Demo" /></a>
  <a href="https://ifieryarrows-copper-mind.hf.space/api/docs"><img src="https://img.shields.io/badge/API_Docs-FastAPI_Swagger-10b981?style=for-the-badge&logo=fastapi&logoColor=white" alt="API Docs" /></a>
  <a href="https://github.com/ifieryarrows/terra-rara/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ifieryarrows/terra-rara/tests.yml?branch=main&style=for-the-badge&label=CI_Tests" alt="CI Tests" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-e29a5f?style=for-the-badge" alt="License: MIT" /></a>
</p>

<p>
  <a href="#multi-horizon-intelligence-stack">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#empirical-benchmarks--model-evolution">Benchmarks</a> ·
  <a href="#workspace--cuprum-companion">Workspace</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

---

> [!IMPORTANT]
> **Informational Research Only:** Terra Rara does not provide trading signals or financial advice. The HTTP API is strictly **snapshot-only** (`backend/app/main.py`): ingestion, LLM scoring, feature generation, inference, and training execute asynchronously in background workers (`backend/worker/runner.py`) or GitHub Actions CI.

## Multi-Horizon Intelligence Stack

Terra Rara forecasts COMEX copper futures (`HG=F`) **returns** — never raw unnormalized prices — across strictly separated horizons:

| Layer | Engine & Target | Calibration & Key Data | Production Role |
| --- | --- | --- | --- |
| **Primary · 5D Tactical** | **3-Seed `TFT-ASRO` + Fail-Open `Chronos-2` (`w=0.25`) + `Tactical 5D v8`** (`target_5d_log_return`) | `sqrt(52)` Newey-West HAC · RSS 7 quantiles (`q02–q98`) · **V2 EWMA-0.94 + HAR-YZ-Rough** stress · **Two-Sided Asymmetric Split CQR** | Weekly trajectory, breakout/scenario levels, stress cones & VSN XAI (`/api/analysis/tft/HG=F`) |
| **Structural · 20D / 60D / 120D** | **`TabM-Quantile` + `LightGBM` + `RidgeCV / Theta`** (`20D: 0.50/0.20/0.30` · `60D: 0.30/0.55/0.15` · `120D: 0.35/0.35/0.30`) | **Live OECD SDMX CLI** (`2026-11`), PostgreSQL `lme_warehouse_data` (`2011–2026`), CFTC COT, COMEX–LME arb, `season_sin` · Gated Split-CQR | Medium- & long-horizon regime, target zone & invalidation (`/api/outlook/long-term/HG=F`) |
| **Event & Commentary** | **`Catalyst Radar v2`** (0–72h exogenous shocks) + **`IFM K2-Horizon-375B`** / OpenRouter / FinBERT | Intentionally decoupled from 5D neural inputs (`include_news_features=False`); multi-tier fail-open routing | Risk narrative, news intelligence & Cuprum dialogue (`/api/news/catalysts`, `/api/commentary`) |
| **Legacy · T+1 Read-Only** | **XGBoost Regressor** *(retired from daily cron & Overview UI)* | `sqrt(252)` · archived `analysis_snapshots` compatibility | Preserved read-only at `/api/analysis`; `screener/` & `backtest/` remain active |

- **Zero-leakage by design:** Weekend ghost bars (`dayofweek >= 5`) are stripped across ingestion, features, and DB cleanup; causal daily targets avoid 1-day double shifts; `Chronos` calls enforce `cross_learning=False`.
- **Two-pillar physical & macro grounding:** Live LME warehouse stocks (`4,036` weekday rows in Postgres), Cash–3M spread (horizon-inverted `-1` on 5D vs. `+1` on 60D–120D), CFTC COT crowding, COMEX–LME arbitrage, and official **OECD SDMX CLI** series.
- **Anti-`TinyBenchmaxxing` honesty:** Models are judged on directional decision utility (`RealHit40`, `TinyFalseHit`, 5-offset post-cost Sharpe, `CSCV PBO`, `DSR`, `90% MCS`) rather than near-zero `MAE` tricks.
- **Graceful fail-open resilience:** Upstream LLM outages fall back to OpenRouter → FinBERT / rule templates; optional explanations (`/api/explain/{symbol}`) and `Chronos-2` fail open without breaking pipeline continuity.

## Architecture

<p align="center">
  <img src="docs/assets/architecture-system.png" alt="Terra Rara System Architecture — Vercel SPA, FastAPI Snapshot-Only API, GitHub Actions, Async Arq Worker, Quality Gate, Supabase Postgres, Redis, Hugging Face Hub" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/forecast-pipeline-5d-lt.png" alt="Terra Rara Multi-Horizon Forecasting Pipeline — 5D Tactical Track and 20D/60D/120D Structural Track converging into Quality Gate and Supabase Snapshot" width="100%" />
</p>

**Core architectural invariants:**
1. **Strict API / worker split:** Read endpoints only query cached DB snapshots (`backend/app/main.py`, `backend/app/long_term_routes.py`); `yfinance`, inference, and retraining execute inside the `arq` worker or CI.
2. **Quality-gated promotion & revision sync:** Candidates never overwrite active metadata until `backend/app/quality_gate.py` passes **and** Hugging Face Hub upload succeeds; workers pull promoted revisions via `sync_tft_artifacts_if_stale`.
3. **Mandatory real-time zero-leakage replay:** Every modeling, weight, or calibration change must pass expanding-origin chronological slice replay (`inputs <= t`, future-corruption mutant `max_diff == 0.0`) before promotion.

See [docs/model-architecture.md](docs/model-architecture.md) for exact hyperparameters, `WeeklyASROPFLoss`, `Tactical 5D v8`, and Quality Gate thresholds, and [docs/operations-and-security.md](docs/operations-and-security.md) for CI schedules, Supabase RLS hardening, and database pooling.

## Empirical Benchmarks & Model Evolution

Evaluated across **70+ models and 98+ strategy variants**: an 8-fold purged expanding-window 5D audit (**2,000 OOS trading days**, 5 weekday offsets, `CSCV PBO`, `DSR`, `90% MCS`), a **December 2026 `Chronos-3` audit**, and a **15-year purged walk-forward + zero-leakage slice replay** on `20D / 60D / 120D` under identical `LightGBM 4.7.0` conditions.

<p align="center">
  <img src="docs/assets/benchmark-frontier.png" alt="70+ Model 5D Audit & 5-Offset Net Sharpe Spread" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/amplitude-polarity-audit.png" alt="Polarity Balance & Anti-TinyBenchmaxxing Audit (2024–2026)" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/model-family-evolution-5d.png" alt="5D Model Family Evolution Frontier (DA % vs. HAC Sharpe)" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/long-term-evolution-frontier.png" alt="Long-Term Structural Engine (20D / 60D / 120D) Family Evolution & Zero-Leakage Audit" width="100%" />
</p>

- **Honest 5D frontier & `Chronos-3` `NO-GO`:** Both evolution plots use **Higher = Better on both axes** (`DA % × Sharpe`), avoiding `MAE/0`'s bias toward near-zero forecasts. Production pairs `TFT-ASRO + Chronos-2` (`6/8` gates, `DA 54.2%`, `HAC SR +0.351`, `MAE/0 0.9944`, `90% MCS`, `1.33 GB` CPU `VmHWM`) with **`Tactical 5D v8`** (`5-Off ActSh4 +0.629`, `PF 1.54`, `RH40 58.3%`, `Tiny 1.3%`). The 5-offset spread highlights realistic `±0.30` overlap across top variants. **`Chronos-3` (`156M–1.5B`) stayed `NO-GO`** (`CSCV PBO = 0.74`, max `DSR = 0.18`, `3.63–7.82 GB` CPU RAM, `6.1–17.6 min` GHA val, covariate orthogonality erosion, and `cross_learning=True` leakage trap — full audit in [docs/reports/chronos3-covariates-and-decision-utility-audit-20261218.md](docs/reports/chronos3-covariates-and-decision-utility-audit-20261218.md)).
- **Long-Term `20D / 60D / 120D` zero-leakage gains (`LightGBM 4.7.0`, `mut_diff = 0.0`):** `20D` (`+ COMEX–LME arb`) lifts `DA 57.9% → 58.6%`, `NOSh +0.72 → +0.91`, `PF 1.44 → 1.53`, `Gate 85.6` (`0` warns), and **`17/25 (68.0%)`** non-overlapping slices (`NetSh8 +1.13`, `PF8 2.38`, `MDD8 -12.1%`, `CumRet8 +58.9%`). `60D` (`+ season_sin`, `γ = 0`) lifts `NOSh +0.43 → +0.50` with positive Sharpe across all 12 weekly offsets (`2Y DA 62.5%`, `R² +0.152`, `1Y DA 67.3%`, `R² +0.186`).
- **Live physical & macro resilience:** Persisting `lme_warehouse_data` in PostgreSQL (`2011–2026`, `4,036` weekday rows) and replacing discontinued FRED OECD CLI series (frozen at `2024-01`) with the official **OECD SDMX API** (`2010-01` → `2026-11`) lifted `120D` apples-to-apples **`DA 57.3% → 59.8%`**, **`NOSh +0.09 → +0.49`**, **`PF 3.07 → 3.18`**, and **`Gate 100.0`**.

<details>
<summary><strong>Full Multi-Horizon &amp; 70+ Model Audit Leaderboard (Expand)</strong></summary>

| Model / Variant | Horizon | Gate / Stability | DA | Sharpe (`HAC` / `NO` / `5-Off 4bp`) | Key Diagnostic | Verdict |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`Tactical 5D v8` (Two-Pillar Active) ★** | `5D` | `90% MCS` | `57.7%` (act) | **`+0.629`** (`PF 1.54`) | `RH40 58.3%`, `Tiny 1.3%`, `LogLoss 1.078` | **Active: best decision-utility & anti-Tiny** |
| **`TFT-ASRO + Chronos-2` (Active Hybrid) ★** | `5D` | **6/8** (`90% MCS`) | **54.2%** | **`+0.351`** (`HAC`) | `MAE/0 0.9944` (#1), `50.9%` polarity | **Active: best 5D trajectory & calibration** |
| `chronos_3_base_473m_clean` (Dec 2026) | `5D` | `PBO 0.74` | `52.5%` | `+0.374` (`5-Off 4bp`) | `3.63 GB` CPU RAM, `17.6 min` GHA (`def`) | **`NO-GO`**: OOM risk & overfit (`DSR 0.09`) |
| `chronos_3_large_1p5b_clean` (Dec 2026) | `5D` | `PBO 0.74` | `51.7%` | `+0.272` (`5-Off 4bp`) | `7.82 GB` CPU RAM, `3.0 GB` disk | **`NO-GO`**: severe OOM, weaker than base |
| `chronos_3_small_156m_clean` (Dec 2026) | `5D` | `PBO 0.74` | `50.9%` | `+0.198` (`5-Off 4bp`) | `1.77 GB` CPU RAM, `6.13 min` GHA (`def`) | **`NO-GO`**: no gain over `Chronos-2` |
| `chronos_3_base_cov_phys` (Dec 2026) | `5D` | `PBO 0.74` | `51.7%` | `+0.096` (`5-Off 4bp`) | Eroded orthogonality vs. `TFT-ASRO` | **`NO-GO`**: covariates hurt blend |
| **`Long-Term 20D v5` (`TabM/LGBM/Ridge`) ★** | `20D` | **`Gate 85.6`** (`0` warn) | **58.6%** | **`+0.907`** (`NOSh`, `PF 1.53`) | `17/25` slices, `RH40 40.0%`, `NetSh8 +1.13` | **Active: COMEX–LME arb + LGBM** |
| **`Long-Term 60D v5` (`TabM/LGBM/Theta`) ★** | `60D` | `Gate 72.9` (live `78.3`) | `58.5%` | **`+0.495`** (`NOSh`, `PF 1.74`) | All 12 offsets `+` (`2Y R² +0.152`) | **Active: `season_sin`, `γ=0`** |
| **`Long-Term 120D v5` (Live OECD SDMX) ★** | `120D` | **`Gate 100.0`** | **59.8%** | **`+0.493`** (`NOSh`, `PF 3.18`) | Live `2026-11` OECD CLI (`3/6` slices) | **Active: replaced dead FRED `2024-01`** |
| `tft_modern_5y_amp` (Standalone) | `5D` | `4/8` | `52.6%` | `+0.280` (`HAC`) | `MAE/0 0.9955`, `49.9%` polarity | Active stabilizer leg inside hybrid |
| `chronos_2_univariate_zs` (120M ZS) | `5D` | **7/8** (`90% MCS`) | `52.7%` | `+0.199` (`HAC`) | **`1.33 GB` CPU RAM, `0.13 min` GHA** | Active foundation leg inside hybrid |
| `chronos_2_cov_core5_zs` (Multivariate) | `5D` | `5/8` | `50.7%` | `+0.039` (`HAC`) | `MAE/0 1.0355` | Raw covariates hurt vs. univariate |
| `timesfm_2p5_200m_zs` | `5D` | `6/8` | `50.9%` | `+0.024` (`HAC`) | Modern SR `-0.175` | Outperformed by `Chronos-2` |
| `chronos_bolt_small_zs` | `5D` | `7/8` | `52.3%` | `+0.120` (`HAC`) | Modern SR `-0.095`, `64.8%` bull skew | Inferior to `Chronos-2` |
| `ridge_volnorm_expanded` / `lgbm` / `catboost` | `5D` | `2/8` | `49.7–51.2%` | `-0.023` to `+0.112` | Weak Pinball / negative modern SR | Rejected on 5D |
| `dlinear` / `patchtst` / `panel_tft_15y` | `5D` | `2–4/8` | `48.2–48.6%` | `-0.241` to `-0.028` | Noise amplification (`MAE/0 1.045–1.080`) | Rejected on 5D |
| `theta_126d` (Statistical baseline) | `5D` | `4/8` | `50.1%` | `-0.109` (`HAC`) | Beaten by `TFT-ASRO` (`p = 0.001`) | Benchmark baseline |
| `tft_asro_15y_macro_cot` (30 feats) | `5D` | `1/8` | `45.6%` | `-0.252` (`HAC`) | Severe 5D overfitting | Moved macro/COT to `long_term/` |

</details>

## Workspace & Cuprum Companion

**Cuprum** is CopperMind's reactive market spirit inside `/dashboard`, shifting dynamically with model consensus, volatility, and RAG-grounded top drivers in plain language (`greeting`, `drivers_reply`, `outlook_reply`):

<div align="center">

| <img src="frontend/public/assets/cuprum/cuprum-molten-bull.png" width="96" alt="Molten Bull" /> | <img src="frontend/public/assets/cuprum/cuprum-tempered-neutral.png" width="96" alt="Tempered Neutral" /> | <img src="frontend/public/assets/cuprum/cuprum-patina-bear.png" width="96" alt="Patina Bear" /> |
| :---: | :---: | :---: |
| **Molten Bull** | **Tempered Neutral** | **Patina Bear** |
| Consensus upside alignment with macro & miner confirmation | Mixed or range-bound signals; surfaces opposing wires calmly | Downside / USD headwind regime with defensive risk-band context |

</div>

| Route | View | Highlights |
| --- | --- | --- |
| `/` | **Landing** | Prerendered hero, live market ticker & interactive platform narrative |
| `/dashboard` | **Market Overview** | 5D trajectory & Tactical bands, Cuprum dialogue, 180D price chart, Finviz-style heatmap & News/Catalyst drawer |
| `/models` | **Model Intelligence** | `TFT-ASRO` XAI focus, Long-Term `20D / 60D / 120D` target zones & macro scorecard |
| `/validation` | **Walk-Forward Validation** | Purged backtest metrics, coverage diagnostics & Quality Gate audits |
| `/system` | **System Status** | Pipeline run telemetry, table stats & API health monitoring |

## Quickstart

**Prerequisites:** Python 3.11+ (`py -3` on Windows), Node.js 18+, PostgreSQL / Supabase URI, optional `IFM_API_KEY` / `OPENROUTER_API_KEY` / `FRED_API_KEY` / `HF_TOKEN`.

```bash
git clone https://github.com/ifieryarrows/terra-rara.git
cd terra-rara

# 1. Backend (snapshot-only API on http://localhost:8000)
cd backend
python -m venv venv && source venv/bin/activate   # Windows: py -3 -m venv venv; venv\Scripts\activate
pip install -r requirements.txt
cp ../env.example .env                             # Configure DATABASE_URL & PIPELINE_TRIGGER_SECRET
uvicorn app.main:app --reload --port 8000

# 2. Frontend (Vite dev server on http://localhost:5173, proxies /api -> :8000)
cd ../frontend
npm install && npm run dev
```

```bash
# Docker Compose alternative (reads root .env for HF_TOKEN)
docker-compose up --build

# Verification suites
cd backend && pytest tests/ -v -m "not online"                          # 96 offline test files
cd ../frontend && npm test && npm run lint && npm run build && npm run check:budgets
```

## Documentation

| Guide | Contents |
| --- | --- |
| [docs/model-architecture.md](docs/model-architecture.md) | Live 5D & `20D/60D/120D` specs, `WeeklyASROPFLoss`, `Tactical 5D v8`, `Asymmetric Split CQR`, Quality Gate thresholds, symbol sets & zero-leakage replay standard |
| [docs/api-reference.md](docs/api-reference.md) | Complete REST API endpoint directory, `curl` examples, response schemas & `POST /api/pipeline/trigger` auth codes |
| [docs/operations-and-security.md](docs/operations-and-security.md) | Environment variables, LLM fallback hierarchy, verified GitHub Actions cron schedules, Supabase RLS/PgBouncer pooling, troubleshooting & repo layout |
| [docs/design/frontend-engineering-guide.md](docs/design/frontend-engineering-guide.md) | Frontend design tokens (`frontend/src/design/`), motion rules, bundle budgets (`190/15/300 KB` gzip) & prerendering |

Empirical postmortems and research audits live in [docs/reports/](docs/reports/) and [docs/research-backlog.md](docs/research-backlog.md).

## Contributing & License

Fork the repo, create a feature branch, run the offline backend & frontend verification checks above, and open a Pull Request via GitHub Issues/PRs.

Released under the **MIT License** — see [LICENSE](LICENSE).
