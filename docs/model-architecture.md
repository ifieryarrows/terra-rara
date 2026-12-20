# Terra Rara · Model Architecture & Research Contracts

[← Back to README](../README.md) · [API Reference](api-reference.md) · [Operations & Security](operations-and-security.md)

This document is the single technical reference for Terra Rara's live forecasting engines, calibration layers, symbol-set governance, quality gates, and mandatory zero-leakage replay standard. All parameters reflect the live code under `backend/deep_learning/`, `backend/long_term/`, and `backend/app/quality_gate.py`.

---

## 1. Horizon Separation & Return Contracts

Targets are **returns** — never raw unnormalized price levels. Low-level price loading (`load_multi_price_data`) is shared for efficiency, while model targets, calibration, and annualization remain strictly isolated:

| Horizon Layer | Module | Target | Annualization | Serving Role |
| --- | --- | --- | --- | --- |
| **Primary · 5D Cumulative** | `deep_learning/` | 5-day cumulative log return (`target_5d_log_return`) as 7 quantiles | `sqrt(52)` Newey-West HAC | Headline weekly trajectory, stress regime, Tactical 5D v8 scenarios & risk bands (`/api/analysis/tft/HG=F`) |
| **Structural · 20D / 60D / 120D** | `long_term/` | 4w / 12w / 26w cumulative log returns as 5 quantiles + 3-class probabilities | Non-overlapping (`12 / 4 / 2`) | Slow fundamental macro, physical LME/COT & positioning regime (`/api/outlook/long-term/HG=F`) |
| **Legacy Read-Only · T+1** | `app/inference.py` | Next-day simple return `(close[t+1]/close[t]) - 1` | `sqrt(252)` | Retired from daily cron & Overview UI; preserved read-only at `/api/analysis` |

Weekend (`dayofweek >= 5`) ghost futures bars are stripped across ingestion (`ingest_prices`), price loading, feature builds (`build_tft_dataframe`), and database cleanup (`dedup_price_bars.py`). Known calendar `day_of_week` is normalized strictly across Mon–Fri (`clip(dayofweek, 0, 4) / 4.0`).

---

## 2. Primary 5D Engine (`TFT-ASRO + Chronos-2 + Tactical 5D v8`)

### 2.1 Live Configuration (`backend/deep_learning/config.py`)

| Parameter | Default | Purpose |
| --- | --- | --- |
| `hidden_size` | `12` | Compact capacity limits overfitting on ~175 independent weekly blocks |
| `hidden_continuous_size` | `6` | Paired compact continuous projection |
| `attention_head_size` | `1` | Single temporal head prevents attention fragmentation |
| `dropout` | `0.30` | Regularization without collapsing directional signal |
| `learning_rate` | `5e-4` | `AdamW` backbone learning rate |
| `output_head_lr_mult` | `0.35` | Output-head weight LR multiplier (biases capped at `0.05x`) |
| `weight_decay` | `1.5e-2` | Decoupled L2 regularization |
| `max_encoder_length` | `15` | 15 trading days (3 weeks) of stationary context |
| `max_prediction_length` | `5` | 5-day cumulative log-return horizon |
| `quantiles` | `(0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)` | 7 strictly non-crossing quantiles |
| `gradient_clip_val` | `0.5` | Gradient norm stabilization |
| `batch_size` | `64` | Chronological mini-batches |
| `val_ratio` / `test_ratio` | `0.12` / `0.10` | Fresher chronological validation and test splits |
| `lookback_days` | `1825` | 5 years of deduplicated weekday futures bars |
| `ensemble_seeds` | `(42, 137, 256, 512, 777)` | 5-seed candidate pool; top-3 retained (`max_ensemble_members=3`) |
| `mrmr_top_k` | `5` | Budget-capped stationary Core-5 encoder set |
| `include_news_features` | `False` | News/FinBERT decoupled into post-model commentary & risk layer |
| `foundation_prior.model_id` | `amazon/chronos-2` | Fail-open univariate zero-shot foundation prior (`cross_learning=False`) |
| `foundation_prior.weight` | `0.25` | Structural blend weight (`context_len=252`, `batch_size=32`, clip ceiling `<= 0.85`) |
| `max_val_mae_vs_naive` | `1.25` | Sanity bound for enabling the foundation prior |
| `max_blend_mae_degradation` | `0.025` | Max tolerated validation MAE/0 degradation on blend |
| `max_da_degradation` | `0.04` | Max tolerated validation DA degradation on blend |
| `max_pos_rate_gap_increase` | `0.12` | Max tolerated shift in positive-rate polarity balance |

> [!NOTE]
> The `foundation_prior.weight=0.25` production default supersedes earlier experimental `80/20` and `65/35` blog/report iterations. Blending uses `orthogonal_light_prior_stabilizer` / `tft_standalone_strong_on_validation` safeguards and fails open to `100%` TFT-ASRO when `Chronos-2` is unavailable or fails validation checks.

### 2.2 Causal Feature Contract (`Core-5`)

- **Time-varying unknown (`mrmr_top_k=5` locked, `include_raw_ma=False`):**
  1. `HG=F_ret5`
  2. `HG=F_close_sma_20_ratio`
  3. `HG=F_signed_vol_ratio`
  4. `HG=F_theta_5d_prior`
  5. `macro_fair_value_zscore` (causal rolling Ridge macro fair-value residual z-score, `hybrid.py`)
- **Time-varying known:** Mon–Fri normalized `day_of_week`. Annual date/month channels and constant static bias channels (`add_target_scales`, `add_encoder_length`, `add_relative_time_idx`) are disabled.
- **Auxiliary non-TFT columns:** Unsigned `*_vol_*` features are stripped from TFT encoder inputs; `realized_vol_20d` is retained strictly for legacy CQR fallback, and `DX_Y_NYB_ret5`, `CL=F_ret5`, `RSI_14` are retained strictly for volatility/stress modeling.

### 2.3 `WeeklyASROPFLoss` & RSS Quantile Aggregation

`WeeklyASROPFLoss` (`backend/deep_learning/models/losses.py`) overrides `Metric.update()` so backpropagation and `val_loss` operate on exact raw batch scale without `MultiHorizonMetric` `B * H` dilution:

| Component | Default Weight | Purpose |
| --- | --- | --- |
| `lambda_weekly_quantile` | `1.00` | Proper-scoring pinball loss across all 7 weekly quantiles |
| `lambda_t1_quantile` | `0.20` | Short-step anchor on matching pinball scale |
| `lambda_subhorizon_quantile` | `0.15` | Smooths intermediate path steps `[t+2..t+4]` |
| `lambda_drift_prior` | `1.25` | L1+L2 zero-drift prior (`|mean|/scale + (mean/scale)^2`) preventing single-sign collapse |
| `lambda_directional` | `0.12` | Batch-demeaned ASRO directional utility (`WeeklyTargetScale`-normalized) |
| Legacy heuristic penalties | `0.00` | `lambda_bias`, `dispersion`, `magnitude`, `naive`, `saturation`, `positive_rate`, `interval` disabled |

Multi-day quantiles aggregate via **root-sum-of-squares (RSS)** (`monotonic_quantiles.py`): additive medians (`sum_h q50_h`) paired with L2 half-widths (`sqrt(sum_h d_{h,q}^2)`), preserving strict monotonicity (`quantile_crossing_rate == 0`) without assuming perfect daily comonotonicity.

### 2.4 Calibration, Volatility Stress & Tactical 5D v8

Every inference path (Train Val, Train Test, `TFTBacktestRunner`, and live `TFTPredictor`) executes the same causal stack with 4-path parity:

1. **Vol-Regime Ridge Prior (`calibration/hybrid.py`):** Soft-gated volatility-regime Ridge (`vol_regime_temp_mult=0.45`, `low_vol_alpha=60`, `high_vol_alpha=80`, fail-open to static Ridge).
2. **Fail-Open `Chronos-2` Foundation Prior (`calibration/foundation_prior.py`):** Univariate trailing `HG=F` closes (`context_len=252`, `cross_learning=False`), mapped into 7 cumulative log-return quantiles and blended only when validation sanity checks pass.
3. **V2 EWMA-0.94 + HAR-YZ-Rough Stress Scale (`calibration/volatility_stress.py`):** Pure-JSON causal engine blending 50% RiskMetrics EWMA-0.94 variance with 50% validation-debiased HAR-YZ-SHAR-HARQ-Rough Ridge variance (Yang-Zhang, Garman-Klass, overnight gaps, semivariance asymmetry, quarticity, local Hurst roughness proxy, cross-asset stress). Produces dual stress heads (`Calm` / `Elevated` / `High Stress`) and unified `cqr_vol_scale`.
4. **Two-Pillar Tactical 5D v8 (`calibration/tactical_5d.py`):** Pure-JSON causal Triple-Barrier decomposition using shock-immune `rv20_5d` barriers:
   - **Head 1A — Breakout vs. Range:** Volatility compression + LME 20d stock flow + CFTC COT open-interest change.
   - **Head 1B — Settled Bull vs. Bear | Breakout:** 2-feature orthogonal pillars — financial/macro `z_dir` + physical copper `z_phys` (LME stock flow, Cash–3M spread inverted `-1` for 5D, COMEX–LME arb).
   - **Excursion & Scenario Heads:** Concave `sqrt_sigma_5d`/`sqrt_rv20_5d` Ridge heads with causal train `p98` winsorization for `MFE_5d` / `MAE_5d`, settled-close conditional targets `E[R | Bull, X]` and `E[R | Bear, X]`, unconditional expectation `clip(p_bull * cond_bull - p_bear * cond_bear, -0.12, 0.12)`, `invalidation_mult=1.05`, non-opposition guard, and `skew_tilt`.
5. **Two-Sided Asymmetric Split CQR (`calibration/conformal.py`):** Volatility-normalized asymmetric calibration (`method="asymmetric_cqr_vol_normalized"`, `base_vol_power=0.50`, `prior_vol_power=0.80`, `shrink_k=0.55`, `k_80_lo/hi` clipped to `[0.80, 1.50]`) driven by Tactical 5D v8 `skew_tilt`. Fails open gracefully to `realized_vol_20d` / symmetric CQR for legacy checkpoints.

### 2.5 Why `Chronos-3` Stayed `NO-GO` (December 2026 Audit)

Tested on 17.5 years (`4,402` weekday `HG=F` bars, 8 purged folds, 5 weekday offsets, 98 strategy variants, Tesla T4 GPU + CPU production profiling):
- **`cross_learning=True` trap:** `Chronos3Pipeline.predict` defaults to `cross_learning=True`, causing `max_diff = 1.3754` batch-to-batch future leakage on sliding windows (`cross_learning=False` restores `0.0` mutant invariance).
- **Orthogonality erosion:** Passing stationary macro/physical covariates to `Chronos-2` or `Chronos-3` raised correlation with `TFT-ASRO` and degraded blended 5-offset Sharpe and Tactical `LogLoss`/`Brier`.
- **Overfitting & CPU budget:** Across 98 trials, `CSCV PBO (S=16) = 0.7448` (max `DSR = 0.1835`). On CPU, `chronos-3-base` (`473M`) requires `3.63 GB` `VmHWM` (`17.6 min` validation with defaults) and `chronos-3-large` (`1.5B`) requires `7.82 GB` — vs. `chronos-2` (`120M`) at `1.33 GB` `VmHWM` (`0.13 min`).
- **Aggregation & 103 quantiles:** `max`/`min` zero-shot excursions degraded `R²` and Spearman vs. Tactical `RidgeCV`, and `103` raw quantiles failed strict `ESRp` tail checks where `Asymmetric Split CQR` stayed inside the `90% MCS`.

Full report: [docs/reports/chronos3-covariates-and-decision-utility-audit-20261218.md](reports/chronos3-covariates-and-decision-utility-audit-20261218.md).

---

## 3. Long-Term Structural Engine v5 (`20D / 60D / 120D`)

Implemented in `backend/long_term/` (`features.py`, `model.py`, `backtest.py`, `service.py`, `schemas.py`). Aligns `HG=F` closes with canonical database `PriceBar` rows while keeping equities, ETFs, and macro series `yfinance`-authoritative.

### 3.1 Orthogonal Committee Weights (`normalized_v5_weights`)

| Horizon | Window | `TabM-Quantile` | `LightGBM` | `RidgeCV` | `Theta` | `gamma` | Key Horizon Signals |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **20D (1 Month)** | 4w | `0.50` | `0.20` | `0.30` | `0.00` | `0.0` | `LEADING_20D_CORE` (`EWY/HG`, `SI/HG`, `AUDUSD/HG`, `HG/CLP`, `COMEX–LME arb`) |
| **60D (1 Quarter)** | 12w | `0.30` | `0.55` | `0.00` | `0.15` | `0.0` | `STRUCTURAL_CORE_FEATURES` (real yield, USD/CNH, LME scarcity/roll yield, COT crowding, `season_sin`) |
| **120D (6 Months)** | 26w | `0.35` | `0.35` | `0.30` | `0.00` | `0.0` | `LEADING_120D_CORE` (live **OECD SDMX CLI** US/CN, Fed liquidity impulse, NFCI, HYG, SMH/EWY) |

- **Model components:** `TabM-Quantile` (`PLR` + rank-1 BatchEnsemble `k=8`, uncentered MADL loss), `LightGBM Quantile` on fold-causal Spearman MRMR (graceful fallback to `HistGradientBoostingRegressor`), `RidgeCV` macro anchor, and damped-trend `Theta` (`phi = 0.85 / 0.90 / 0.92`).
- **Calibration:** Overlap-aware Gated Split-CQR (engages only when realized OOS PI80 drifts outside `[0.75, 0.86]`) + analytical kurtosis & causal OOF 3-class probability calibration + full active-committee `key_drivers`.
- **Resilient live physical & macro feeds (`physical_feeds.py`):**
  - `lme_warehouse_data` persisted in PostgreSQL (`2011–2026`, `4,036` weekday rows) with `IS DISTINCT FROM` delta-only upserts, `begin_nested()` savepoint isolation, and SQLite chunking (`batch_size=150`).
  - **Official OECD SDMX CLI API** (`2010-01` → `2026-11`, `203` months) replacing discontinued FRED `USALOLITONOSTSAM` / `CHNLOLITONOSTSAM` series (frozen at `2024-01`), with fail-open FRED fallback.
  - Extreme backwardation scorecard inversion aligned to horizon (`-1` on 5D vs. `+1` on 60D–120D).

### 3.2 Verified Apples-to-Apples Results (`LightGBM 4.7.0` + Zero-Leakage Replay)

| Horizon | Old Baseline | Active Upgraded Model | Zero-Leakage Replay Highlight |
| --- | --- | --- | --- |
| **20D** | `DA 57.9%`, `NOSh +0.72`, `PF 1.44`, `Gate 80.0` | **`DA 58.6%`, `NOSh +0.91`, `PF 1.53`, `Gate 85.6` (0 warns)** | 25 NoOv slices (`mut_diff=0.0`): `17/25 (68.0%)`, `PI80 80.0%`, `RH40 40.0%`, `NetSh8 +1.13`, `PF8 2.38`, `MDD8 -12.1%`, `CumRet8 +58.9%` |
| **60D** | `DA 59.7%`, `NOSh +0.43`, `PF 1.77`, `Gate 78.3` | **`DA 58.5%`, `NOSh +0.50`, `PF 1.74`, `Gate 72.9` (live `78.3`)** | 12 NoOv slices: `7/12 (58.3%)`, `PI80 66.7%`, `NetSh8 +0.17`; 2Y multi-offset `DA 62.5%`, `R² +0.152`, `NetSh8 +0.73` (`min +0.01`); 1Y `DA 67.3%`, `R² +0.186`, `NetSh8 +0.66` (`min +0.03`) |
| **120D** | Dead FRED `2024-01`: `DA 57.3%`, `NOSh +0.09`, `PF 3.07`, `Gate 99.7` | **Live OECD SDMX: `DA 59.8%`, `NOSh +0.49`, `PF 3.18`, `Gate 100.0`** | Live `2026-11` OECD CLI (`3/6` slices vs `2/6`) |

---

## 4. Scientific Quality Gate v2 (`backend/app/quality_gate.py`)

Candidate models never overwrite active serving rows or Hugging Face Hub state directly. Active serving queries filter `quality_gate_passed.is_(True)`, and workers call `sync_tft_artifacts_if_stale` (tracking `.hf_revision`) before inference.

### 4.1 Primary 5D Blocking Thresholds (`evaluate_quality_gate`)

| Gate Metric | Threshold | Rationale |
| --- | --- | --- |
| **Weekly Directional Accuracy** | `>= 0.49` (`>= 0.47` if `150 <= N < 300`, `>= 0.45` if `N < 150`) | Sample-size-aware directional edge floor |
| **Weekly Magnitude Ratio** | `[0.02, 2.50]` (`raw <= 3.0`) | Prevents trivial zero collapse or explosion |
| **Weekly MAE vs. Naive Zero** | `<= 1.12` | Guards point accuracy under noisy commodity returns |
| **Weekly Sign Collapse Guard** | Rejects `pred_pos > 0.92` (`actual < 0.67`) or `< 0.08` (`actual > 0.33`) | Blocks degenerate single-direction collapse |
| **Weekly PI80 Coverage** | Binomial band around `0.80` (`±[0.08, 0.18]`, `width_ratio <= 2.2`) | Sample-size-aware 80% interval calibration |
| **Weekly PI96 Coverage** | `>= 0.88` (`>= 0.85` if `n_eff < 25`, `width_ratio <= 3.2`) | Tail risk band validity |
| **Weekly HAC Sharpe Ratio** | `>= -0.35` (`sqrt(52)` Newey-West HAC) | Adjusts for overlapping MA(4) return autocorrelation |
| **Quantile Crossing Rate** | `<= 0.001` (raw, ordered & post-CQR) | Zero tolerance for quantile inversions |

T+1 `sharpe_ratio`, `tail_capture_rate`, and variance ratio are non-blocking diagnostics on weekly-primary TFT models. `evaluate_quality_gate_v2` and `evaluate_long_term_quality_gate` implement the 3-tier scientific gate (Structural Invariants, Proper Scoring/CC_p, Econometric Edge + non-bypassable `TinyBenchmaxxing` checks).

### 4.2 Mandatory Real-Time Zero-Leakage Replay Gate

No modeling, feature, ensemble-weight, or calibration change (5D or Long-Term) may be accepted or promoted from aggregate summary tables alone. Every change must:
1. Pass a strictly causal expanding-origin chronological replay (inputs truncated `<= t`, unsettled targets `> t - H` masked).
2. Verify future-corruption mutant invariance (`max_diff == 0.0`).
3. Report **both** a non-overlapping slice-by-slice table (entry → settlement dates, realized vs. predicted `%` and `[q10, q90]`, direction hit/miss, `|pred|/|actual|`, PI80, post-cost net PnL) **and** aggregate replay metrics (`Dir %`, `PI80 %`, `MAE`, `R²`, `RealHit40`, `TinyFalseHit`, multi-offset 4bp/8bp net Sharpe/PF/MDD/CumRet).

---

## 5. Symbol Sets, Screener & Artifact Sync

### 5.1 Symbol Sets (`backend/config/symbol_sets/`)

- `active.json` (v2.0.0, **17 symbols**): `HG=F` target context + mandatory `DX-Y.NYB`, `CL=F` + 15 screener-selected tickers (`COPX`, `PICK`, `SCCO`, `FCX`, `RIO`, `HBM.TO`, `BHP`, `LUN.TO`, `XME`, `FXA`, `VALE`, `GXC`, `CEW`, `PL=F`, `ALI=F`).
- `champion.json`: previous production backup.
- `challenger.json`: weekly rolling screener output (manual promotion only).
- **Dashboard display quotes (14 symbols, `YFINANCE_SYMBOLS`):** `HG=F, DX-Y.NYB, CL=F, FXI, COPX, COPJ, BHP, FCX, SCCO, RIO, TECK, LUN.TO, IVN.TO, 2899.HK`.

### 5.2 Screener CLI (`backend/screener/`)

```bash
cd backend

# Build ~3,000-ticker candidate universe from seeds
py -3 -m screener universe_builder --config config/screener_config.yaml

# Run pairwise correlation, partial corr (^GSPC/UUP), and frozen lead-lag screening
py -3 -m screener feature_screener --universe artifacts/universes/latest/universe.json
```

Uses dual deterministic fingerprints: `content_fingerprint` (analysis content only) and `output_fingerprint` (full envelope with metadata).

### 5.3 Model Persistence (`ifieryarrows/copper-mind-tft`)

| Artifact | Purpose |
| --- | --- |
| `best_tft_asro.ckpt`, `_seed1.ckpt`, `_seed2.ckpt` | Accepted 3-seed PyTorch Lightning ensemble checkpoints |
| `tft_metadata.json` | Metrics, quality-gate report, foundation prior & hybrid configs |
| `conformal_calibration.json` | Asymmetric Split CQR, Tactical 5D v8 & HAR-YZ-Rough JSON state |
| `optuna_results.json` | Validation-selected hyperparameter overrides (manual/monthly search) |
| `artifact_manifest.json` | SHA-256 hashes & contract verification metadata |
| `pca_finbert.joblib` | Optional FinBERT 768→8 PCA artifact (post-model / legacy news mode) |

### 5.4 Catalyst Radar v2 & Legacy XGBoost

- **Catalyst Radar v2 (`/api/news/catalysts`):** Multi-source 0–72h exogenous copper catalyst detector surfaced alongside post-model sentiment and Cuprum dialogue. News/FinBERT embeddings stay intentionally decoupled (`include_news_features=False`) from the 5D neural core.
- **Legacy XGBoost (`T+1`):** Routine daily snapshots and Sunday retrains are retired. Existing `/api/analysis` and `/api/analysis/consensus` endpoints stay read-only for backward compatibility.

### 5.5 Local Training Commands

```bash
cd backend

# Default 5D TFT-ASRO + Chronos-2 + Tactical 5D v8 training (requires DATABASE_URL)
py -3 -m deep_learning.training.trainer --symbol HG=F

# Deterministic validation replay
py -3 -m deep_learning.training.trainer --symbol HG=F --deterministic-weekly-validation

# Standalone quality gate check
py -3 scripts/tft_quality_gate.py

# Manual Optuna TPE hyperparameter search (skipped on weekly scheduled cron)
py -3 -m deep_learning.training.hyperopt --n-trials 30
```
