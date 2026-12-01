"""Zero-leakage Two-Suite Verification Audit CLI for CopperMind 5D.

Suite 2: 18 pre-specified historical copper weeks (2014-2026) with hard
         cutoff truncation ``date <= cutoff_date`` (zero future data seen
         during seeding/feature-build/MRMR/scaler/TFT/Wide-Ridge/HAR-GJR/CQR)
         + Mutant Zero-Leakage Check at ``2025-04-03``.
Suite 1: Accepted 8-Fold Expanding-Window Institutional Benchmark
         (2,000 OOS trading days, 400 non-overlapping weeks, 750d Modern slice,
         4 institutional pillars + amplitude/neutral-rate audit + baselines).

Usage (CI matrix shards + aggregator, or single full run):
  python scripts/tft_realtime_benchmark_audit.py --mode shard --shard rt_0 --output /tmp/rt_0.json
  python scripts/tft_realtime_benchmark_audit.py --mode aggregate --input-dir /tmp/audit_shards --output /tmp/audit_results.json
  python scripts/tft_realtime_benchmark_audit.py --mode full --output /tmp/audit_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_DB_PATH = Path("/tmp/audit_17y.db")
DEFAULT_WORK_CWD = Path("/tmp/audit_work")

EVENT_CUTOFFS: list[tuple[str, str, str]] = [
    ("2014-03-07", "Important", "China Chaori Default Crash"),
    ("2015-08-21", "Important", "China Yuan Deval Crash"),
    ("2016-11-08", "Important", "US Election Breakout"),
    ("2018-06-14", "Important", "US-China Trade War Escalation"),
    ("2019-07-15", "Calm", "Calm Range-Bound Control"),
    ("2020-03-12", "Important", "COVID-19 First Crash"),
    ("2020-03-19", "Important", "COVID-19 Peak Stress Reversal"),
    ("2021-05-10", "Important", "2021 Supercycle ATH Reversal"),
    ("2022-03-04", "Important", "Russia-Ukraine Commodity Shock"),
    ("2022-06-15", "Important", "Fed 75bp / China Lockdown Crash"),
    ("2022-11-03", "Medium", "China Zero-COVID Reopening Rally"),
    ("2023-10-16", "Calm", "Calm Range-Bound Control"),
    ("2024-05-15", "Important", "May 2024 COMEX Squeeze Peak"),
    ("2024-05-21", "Important", "May 2024 Post-Squeeze Unwind"),
    ("2024-09-23", "Medium", "China PBOC Stimulus Rally"),
    ("2025-04-03", "Important", "April 2025 US Tariff Crash"),
    ("2025-04-08", "Important", "April 2025 Tariff Relief Snapback"),
    ("2026-11-05", "Important", "Nov 2026 High-Stress Selloff"),
]


def _setup_env(db_path: Path) -> None:
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["PYTHONHASHSEED"] = "42"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.pop("TFT_FEATURE_SNAPSHOT_PATH", None)
    os.environ.pop("TFT_DATA_AS_OF", None)
    DEFAULT_WORK_CWD.mkdir(parents=True, exist_ok=True)
    os.chdir(DEFAULT_WORK_CWD)


def _seed_17y_db(db_path: Path) -> None:
    import numpy as np
    import pandas as pd
    import yfinance as yf
    from sqlalchemy import func

    from app.db import SessionLocal, init_db
    from app.models import PriceBar
    from app.price_utils import is_weekend_bar

    if db_path.exists():
        db_path.unlink()

    active_syms = json.loads(
        (BACKEND_DIR / "config" / "symbol_sets" / "active.json").read_text(encoding="utf-8")
    )["symbols"]
    all_syms = ["HG=F"] + [s for s in active_syms if s != "HG=F"]
    print(f"Downloading 17.5y OHLCV (2009-06-01..2026-11-30) for {len(all_syms)} symbols...", flush=True)

    raw = yf.download(
        tickers=all_syms,
        start="2009-06-01",
        end="2026-11-30",
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    init_db()
    now_utc = datetime.now(timezone.utc)
    total_inserted = 0
    with SessionLocal() as session:
        for sym in all_syms:
            df = None
            if isinstance(raw.columns, pd.MultiIndex):
                if sym in raw.columns.get_level_values(0):
                    df = raw[sym].copy()
            elif len(all_syms) == 1:
                df = raw.copy()
            if df is None or df.dropna(how="all").empty:
                for _attempt in range(3):
                    df = yf.Ticker(sym).history(
                        start="2009-06-01", end="2026-11-30", interval="1d", auto_adjust=False
                    )
                    if df is not None and not df.dropna(how="all").empty:
                        break
                    time.sleep(1.5)
            if df is None or df.dropna(how="all").empty:
                print(f"  WARNING: {sym} empty!", flush=True)
                continue

            df = df.copy()
            idx = pd.to_datetime(df.index)
            if idx.tz is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            df.index = idx

            rows = []
            seen_dates = set()
            for ts, r in df.iterrows():
                c = pd.to_numeric(r.get("Close"), errors="coerce")
                if not np.isfinite(c) or c <= 0.0:
                    continue
                dt_naive = pd.Timestamp(ts).normalize().to_pydatetime()
                dt_utc = dt_naive.replace(tzinfo=timezone.utc)
                if is_weekend_bar(dt_utc, symbol=sym):
                    continue
                dkey = dt_utc.date()
                if dkey in seen_dates:
                    continue
                seen_dates.add(dkey)
                o = pd.to_numeric(r.get("Open"), errors="coerce")
                h = pd.to_numeric(r.get("High"), errors="coerce")
                l = pd.to_numeric(r.get("Low"), errors="coerce")
                v = pd.to_numeric(r.get("Volume"), errors="coerce")
                ac = pd.to_numeric(r.get("Adj Close"), errors="coerce")
                rows.append(
                    PriceBar(
                        symbol=sym,
                        date=dt_utc,
                        open=float(o) if np.isfinite(o) else float(c),
                        high=float(h) if np.isfinite(h) else float(c),
                        low=float(l) if np.isfinite(l) else float(c),
                        close=float(c),
                        adj_close=float(ac) if (np.isfinite(ac) and ac > 0.0) else float(c),
                        volume=float(v) if (np.isfinite(v) and v >= 0.0) else 0.0,
                        fetched_at=now_utc,
                    )
                )
            session.bulk_save_objects(rows)
            session.commit()
            total_inserted += len(rows)
            dmin = min(seen_dates).isoformat() if seen_dates else "None"
            dmax = max(seen_dates).isoformat() if seen_dates else "None"
            print(f"  {sym:10s}: {len(rows):5d} bars | {dmin} .. {dmax}", flush=True)

        n_hg = session.query(func.count(PriceBar.id)).filter(PriceBar.symbol == "HG=F").scalar()
    if not n_hg or int(n_hg) < 3500:
        raise RuntimeError(f"Insufficient HG=F history downloaded ({n_hg} bars)")
    print(f"Seeded {db_path} cleanly: total_bars={total_inserted}, HG=F={n_hg}", flush=True)


def _predict_c2_cached(
    closes: "np.ndarray",
    df: "pd.DataFrame",
    origin_pos: "np.ndarray",
    *,
    context_len: int,
    chronos_pipe: Any,
    memo: dict[str, "np.ndarray"],
) -> Optional["np.ndarray"]:
    import numpy as np
    import pandas as pd
    from deep_learning.calibration.foundation_prior import predict_chronos2_weekly_log_quantiles

    if chronos_pipe is None or len(origin_pos) == 0:
        return None
    dates_str = [pd.Timestamp(df.index[int(p)]).strftime("%Y-%m-%d") for p in origin_pos]
    missing_idx = [i for i, d in enumerate(dates_str) if d not in memo]
    if missing_idx:
        req_pos = np.asarray([int(origin_pos[i]) for i in missing_idx], dtype=int)
        pred_sub = predict_chronos2_weekly_log_quantiles(
            closes,
            req_pos,
            horizon=5,
            context_len=int(context_len),
            batch_size=32,
            pipeline=chronos_pipe,
            allow_runtime=True,
        )
        if pred_sub is not None:
            for j, orig_i in enumerate(missing_idx):
                memo[dates_str[orig_i]] = pred_sub[j].astype(np.float64)

    out = np.full((len(origin_pos), 7), np.nan, dtype=np.float64)
    hits = 0
    for i, d in enumerate(dates_str):
        val = memo.get(d)
        if val is not None and np.isfinite(val).all():
            out[i] = val
            hits += 1
    return out if hits > 0 else None


def _cleanup_mem() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _train_and_calibrate_cutoff(
    cutoff_date_str: str,
    cfg_base,
    chronos_pipe: Any,
    c2_memo: dict[str, Any],
    tmp_dir: Path,
    db_path: Path,
) -> dict:
    import numpy as np
    import pandas as pd
    from pytorch_forecasting import TimeSeriesDataSet

    from app.db import SessionLocal
    from deep_learning.calibration.conformal import apply_weekly_cqr, fit_weekly_cqr
    from deep_learning.calibration.foundation_prior import (
        apply_foundation_prior_to_ordered_path,
        evaluate_foundation_prior_on_validation,
    )
    from deep_learning.calibration.hybrid import (
        apply_theta_hybrid_shift_to_path,
        fit_causal_linear_prior,
        fit_linear_hybrid_blend,
        fit_theta_hybrid_blend,
        predict_causal_linear_prior,
        resolve_hybrid_prior_values,
    )
    from deep_learning.calibration.volatility_stress import (
        fit_har_gjr_volatility_stress,
        resolve_cqr_vol_scale,
    )
    from deep_learning.data.dataset import _identity_target_normalizer, create_eval_dataloader, create_train_dataloader
    from deep_learning.data.feature_store import build_tft_dataframe
    from deep_learning.models.monotonic_quantiles import aggregate_weekly_quantiles_np
    from deep_learning.models.tft_copper import get_variable_importance, load_tft_model
    from deep_learning.training.metrics import (
        apply_weekly_median_cap_np,
        cumulative_horizon,
        directional_accuracy,
        resolve_weekly_median_cap,
        summarize_dataloader_target_scale,
    )
    from deep_learning.training.trainer import (
        WEEKLY_INTERVAL_CONDITIONING_FEATURE,
        _dataset_origin_row_positions,
        _evaluate_seed_member_stats,
        _filter_ensemble_members,
        _predict_quantiles_to_np,
        _train_single_tft_seed,
    )

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["TFT_DATA_AS_OF"] = f"{cutoff_date_str}T23:59:59Z"
    os.environ.pop("TFT_FEATURE_SNAPSHOT_PATH", None)

    cfg = replace(
        cfg_base,
        training=replace(
            cfg_base.training,
            checkpoint_dir=str(tmp_dir / "checkpoints"),
            best_model_path=str(tmp_dir / "best_tft_asro.ckpt"),
        ),
    )

    with SessionLocal() as s:
        master_df, tv_unknown, tv_known, target_cols, last_close = build_tft_dataframe(
            s,
            cfg,
            apply_mrmr=True,
            use_snapshot=False,
            drop_missing_target=True,
        )

    assert master_df.index.max() <= pd.Timestamp(cutoff_date_str), (
        f"Leakage! max date {master_df.index.max()} > {cutoff_date_str}"
    )
    assert (pd.Timestamp(cutoff_date_str) - master_df.index.max()).days <= 4, (
        f"Cutoff bar dropped! cutoff={cutoff_date_str}, max={master_df.index.max()}"
    )

    n_all = len(master_df)
    val_size = max(120, min(160, int(n_all * 0.14)))
    purge_gap = 5
    val_end_pos = n_all
    val_start_pos = val_end_pos - val_size
    train_end_pos = val_start_pos - purge_gap
    assert train_end_pos >= cfg.model.max_encoder_length + 60, f"Too few train rows ({train_end_pos}) at {cutoff_date_str}"

    train_cutoff = int(master_df["time_idx"].iloc[train_end_pos - 1])
    val_start_idx = int(master_df["time_idx"].iloc[val_start_pos])
    val_cutoff = int(master_df["time_idx"].iloc[val_end_pos - 1])
    target_col = target_cols[0]

    training_ds = TimeSeriesDataSet(
        master_df[master_df["time_idx"] <= train_cutoff],
        time_idx="time_idx",
        target=target_col,
        group_ids=["group_id"],
        max_encoder_length=cfg.model.max_encoder_length,
        max_prediction_length=cfg.model.max_prediction_length,
        time_varying_unknown_reals=tv_unknown,
        time_varying_known_reals=tv_known,
        static_categoricals=["group_id"],
        target_normalizer=_identity_target_normalizer(),
        allow_missing_timesteps=True,
        add_relative_time_idx=False,
        add_target_scales=False,
        add_encoder_length=False,
    )
    validation_ds = TimeSeriesDataSet.from_dataset(
        training_ds,
        master_df[
            (master_df["time_idx"] >= val_start_idx - cfg.model.max_encoder_length)
            & (master_df["time_idx"] <= val_cutoff)
        ],
        stop_randomization=True,
    )

    val_dl = create_eval_dataloader(validation_ds, cfg)
    seed0_dl = create_train_dataloader(training_ds, cfg, seed=cfg.training.ensemble_seeds[0])
    train_scale_audit = summarize_dataloader_target_scale(seed0_dl, horizon=5)
    weekly_median_cap = resolve_weekly_median_cap(
        train_scale_audit,
        abs_median_multiple=cfg.weekly_loss.weekly_median_cap_abs_median_multiple,
        mean_abs_multiple=cfg.weekly_loss.weekly_median_cap_mean_abs_multiple,
        std_multiple=cfg.weekly_loss.weekly_median_cap_std_multiple,
    )
    cfg = replace(cfg, weekly_loss=replace(cfg.weekly_loss, weekly_median_cap=weekly_median_cap))

    train_eval_dl = create_eval_dataloader(training_ds, cfg)
    train_actual_path: Optional[np.ndarray] = None
    val_actual_path: Optional[np.ndarray] = None
    seed_records: list[dict] = []

    for seed_idx, seed in enumerate(cfg.training.ensemble_seeds):
        seed_ckpt_dir = Path(cfg.training.checkpoint_dir) / f"seed_{seed}"
        seed_dest = Path(cfg.training.best_model_path).parent / (
            "best_tft_asro.ckpt" if seed_idx == 0 else f"best_tft_asro_seed{seed_idx}.ckpt"
        )
        train_dl_s = create_train_dataloader(training_ds, cfg, seed=seed)
        _, _, best_path, sel_meta = _train_single_tft_seed(
            training_ds=training_ds,
            train_dl=train_dl_s,
            val_dl=val_dl,
            cfg=cfg,
            seed=seed,
            ckpt_dir=seed_ckpt_dir,
            destination_path=seed_dest,
            use_asro=True,
            weekly_target_scale=float(train_scale_audit.get("actual_weekly_std") or 0.0) or None,
            allow_soup=True,
        )
        if not best_path or not seed_dest.exists():
            continue
        m_seed = load_tft_model(str(seed_dest))
        if val_actual_path is None:
            p_val, val_actual_path = _predict_quantiles_to_np(m_seed, val_dl, cfg, return_y=True, ordered=True)
        else:
            p_val = _predict_quantiles_to_np(m_seed, val_dl, cfg, return_y=False, ordered=True)
        if train_actual_path is None:
            p_tr, train_actual_path = _predict_quantiles_to_np(m_seed, train_eval_dl, cfg, return_y=True, ordered=True)
        else:
            p_tr = _predict_quantiles_to_np(m_seed, train_eval_dl, cfg, return_y=False, ordered=True)

        stats = _evaluate_seed_member_stats(
            p_val,
            val_actual_path,
            p_tr,
            cfg,
            val_loss=float(sel_meta.get("effective_val_loss", float("inf"))),
            already_ordered=True,
        )
        seed_records.append(
            {
                "seed": int(seed),
                "path": str(seed_dest),
                "model": m_seed,
                "pred_val": p_val,
                **stats,
            }
        )

    accepted_records, member_diag = _filter_ensemble_members(seed_records)
    models = [rec["model"] for rec in accepted_records]
    val_pred_np = (
        np.mean(np.stack([rec["pred_val"] for rec in accepted_records], axis=0), axis=0)
        if len(accepted_records) > 1
        else accepted_records[0]["pred_val"].copy()
    )
    n_val = min(len(val_actual_path), len(val_pred_np))

    val_origin_pos = _dataset_origin_row_positions(
        master_df,
        validation_ds,
        horizon=5,
        start_exclusive=val_start_idx - 2,
        end_inclusive=val_cutoff - 5,
        expected_count=n_val,
    )
    assert val_origin_pos is not None and len(val_origin_pos) == n_val, (
        f"val_origin_pos mismatch at {cutoff_date_str}: "
        f"got {None if val_origin_pos is None else len(val_origin_pos)} vs n_val={n_val}"
    )

    median_idx = len(cfg.model.quantiles) // 2
    val_ordered, _ = apply_weekly_median_cap_np(
        val_pred_np[:n_val],
        weekly_median_cap=weekly_median_cap,
        quantiles=tuple(cfg.model.quantiles),
        horizon=5,
        already_ordered=True,
    )
    val_weekly_q = aggregate_weekly_quantiles_np(val_ordered[:, :5, :], median_idx=median_idx)
    val_weekly_actual = cumulative_horizon(val_actual_path[:n_val], horizon=5)
    expected_val_5d = pd.to_numeric(
        master_df["target_5d_log_return"].iloc[val_origin_pos], errors="coerce"
    ).to_numpy(dtype=np.float64)
    assert np.allclose(val_weekly_actual, expected_val_5d, atol=1e-4, equal_nan=False), (
        f"val_origin_pos alignment mismatch at {cutoff_date_str}!"
    )

    linear_prior_params = fit_causal_linear_prior(
        master_df,
        train_end_pos=train_end_pos,
        target_col="target_5d_log_return",
        horizon=5,
    )
    hybrid_blend: dict = {"enabled": False, "prior_type": "none", "w_tft": 1.0, "w_theta": 0.0, "w_prior": 0.0, "reason": "not_evaluated"}
    if linear_prior_params.get("enabled"):
        val_linear_pred = predict_causal_linear_prior(master_df, val_origin_pos, linear_prior_params)
        if val_linear_pred is not None and len(val_linear_pred) >= n_val:
            accepted_train_means = [
                float(rec["train_pred_mean"])
                for rec in accepted_records
                if rec.get("train_pred_mean") is not None and np.isfinite(float(rec["train_pred_mean"]))
            ]
            tr_mu = float(np.mean(accepted_train_means)) if accepted_train_means else 0.0
            hybrid_blend = fit_linear_hybrid_blend(
                val_weekly_actual,
                val_weekly_q[:, median_idx],
                val_linear_pred[:n_val],
                linear_prior_params=linear_prior_params,
                tft_train_mean=tr_mu,
                horizon=5,
            )
    theta_col = f"{cfg.feature_store.target_symbol.replace('.', '_').replace('-', '_')}_theta_5d_prior"
    if not hybrid_blend.get("enabled") and theta_col in master_df.columns:
        val_theta_prior = (
            pd.to_numeric(master_df[theta_col].iloc[val_origin_pos], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        hybrid_blend = fit_theta_hybrid_blend(
            val_weekly_actual,
            val_weekly_q[:, median_idx],
            val_theta_prior[:n_val],
            horizon=5,
        )

    if hybrid_blend.get("enabled"):
        val_prior_vals = resolve_hybrid_prior_values(master_df, val_origin_pos, hybrid_blend)
        if val_prior_vals is not None and len(val_prior_vals) >= n_val:
            val_pred_np[:n_val] = apply_theta_hybrid_shift_to_path(
                val_pred_np[:n_val],
                val_prior_vals[:n_val],
                hybrid_blend=hybrid_blend,
                quantiles=tuple(cfg.model.quantiles),
                horizon=5,
                already_ordered=True,
            )
            val_ordered, _ = apply_weekly_median_cap_np(
                val_pred_np[:n_val],
                weekly_median_cap=weekly_median_cap,
                quantiles=tuple(cfg.model.quantiles),
                horizon=5,
                already_ordered=True,
            )
            val_weekly_q = aggregate_weekly_quantiles_np(val_ordered[:, :5, :], median_idx=median_idx)

    foundation_prior: dict = {"enabled": False, "weight": 0.0}
    if chronos_pipe is not None and "target_close" in master_df.columns:
        closes = pd.to_numeric(master_df["target_close"], errors="coerce").to_numpy(dtype=np.float64)
        val_fnd_q = _predict_c2_cached(
            closes,
            master_df,
            val_origin_pos,
            context_len=int(cfg.foundation_prior.context_len),
            chronos_pipe=chronos_pipe,
            memo=c2_memo,
        )
        if val_fnd_q is not None:
            foundation_prior = evaluate_foundation_prior_on_validation(
                val_weekly_actual,
                val_weekly_q,
                val_fnd_q,
                weight=float(cfg.foundation_prior.weight),
                model_id=str(cfg.foundation_prior.model_id),
                context_len=int(cfg.foundation_prior.context_len),
                max_val_mae_vs_naive=float(cfg.foundation_prior.max_val_mae_vs_naive),
                max_blend_mae_degradation=float(cfg.foundation_prior.max_blend_mae_degradation),
                max_da_degradation=float(cfg.foundation_prior.max_da_degradation),
                max_pos_rate_gap_increase=float(cfg.foundation_prior.max_pos_rate_gap_increase),
                quantiles=tuple(cfg.model.quantiles),
            )
            if foundation_prior.get("enabled"):
                val_pred_np[:n_val] = apply_foundation_prior_to_ordered_path(
                    val_pred_np[:n_val],
                    val_fnd_q,
                    foundation_prior=foundation_prior,
                    quantiles=tuple(cfg.model.quantiles),
                    horizon=5,
                )
                val_ordered, _ = apply_weekly_median_cap_np(
                    val_pred_np[:n_val],
                    weekly_median_cap=weekly_median_cap,
                    quantiles=tuple(cfg.model.quantiles),
                    horizon=5,
                    already_ordered=True,
                )
                val_weekly_q = aggregate_weekly_quantiles_np(val_ordered[:, :5, :], median_idx=median_idx)

    val_rv20 = pd.to_numeric(master_df[WEEKLY_INTERVAL_CONDITIONING_FEATURE], errors="coerce").to_numpy(dtype=np.float64)[val_origin_pos]
    har_gjr_params = fit_har_gjr_volatility_stress(
        master_df,
        train_end_pos=train_end_pos,
        val_origin_pos=val_origin_pos,
        horizon=5,
    )
    val_cqr_vol = resolve_cqr_vol_scale(
        master_df,
        val_origin_pos,
        har_gjr_params=har_gjr_params,
        fallback_vol=val_rv20,
    )
    cqr_params = fit_weekly_cqr(
        val_weekly_actual,
        val_weekly_q,
        quantiles=tuple(cfg.model.quantiles),
        realized_vol=val_cqr_vol,
    )
    val_wq_cqr = apply_weekly_cqr(
        val_weekly_q,
        quantiles=tuple(cfg.model.quantiles),
        cqr_params=cqr_params,
        realized_vol=val_cqr_vol,
    )
    val_med = val_wq_cqr[:, median_idx]
    val_mr = float(np.median(np.abs(val_med)) / max(float(np.median(np.abs(val_weekly_actual))), 1e-8))
    val_da = float(directional_accuracy(val_weekly_actual, val_med))
    var_importance = get_variable_importance(models[0], val_dataloader=val_dl)

    return {
        "cutoff_date": master_df.index.max().strftime("%Y-%m-%d"),
        "master_df": master_df,
        "training_ds": training_ds,
        "models": models,
        "cfg": cfg,
        "tv_unknown": tv_unknown,
        "tv_known": tv_known,
        "target_cols": target_cols,
        "last_close": float(last_close),
        "weekly_median_cap": weekly_median_cap,
        "linear_prior_params": linear_prior_params,
        "hybrid_blend": hybrid_blend,
        "foundation_prior": foundation_prior,
        "har_gjr": har_gjr_params,
        "cqr_params": cqr_params,
        "member_diag": member_diag,
        "val_da": val_da,
        "val_mr": val_mr,
        "var_importance": var_importance,
    }


def _apply_stack_to_weekly_predictions(
    raw_ensemble_path: "np.ndarray",
    master_df: "pd.DataFrame",
    origin_pos: "np.ndarray",
    bundle: dict,
    chronos_pipe: Any,
    c2_memo: dict[str, Any],
):
    import numpy as np
    import pandas as pd

    from deep_learning.calibration.conformal import apply_weekly_cqr
    from deep_learning.calibration.foundation_prior import apply_foundation_prior_to_ordered_path
    from deep_learning.calibration.hybrid import (
        apply_theta_hybrid_shift_to_path,
        predict_causal_linear_prior,
        resolve_hybrid_prior_values,
    )
    from deep_learning.calibration.volatility_stress import resolve_cqr_vol_scale
    from deep_learning.models.monotonic_quantiles import aggregate_weekly_quantiles_np
    from deep_learning.training.metrics import apply_weekly_median_cap_np
    from deep_learning.training.trainer import WEEKLY_INTERVAL_CONDITIONING_FEATURE

    cfg = bundle["cfg"]
    q_levels = tuple(cfg.model.quantiles)
    med_idx = len(q_levels) // 2

    pure_wq = aggregate_weekly_quantiles_np(raw_ensemble_path[:, :5, :], median_idx=med_idx)
    pure_med = pure_wq[:, med_idx].copy()

    # Always compute standalone Wide Ridge prediction for diagnostics even if hybrid gate is off
    wide_med = np.zeros(len(origin_pos), dtype=np.float64)
    lpp = bundle.get("linear_prior_params") or {}
    if lpp.get("enabled"):
        raw_wide = predict_causal_linear_prior(master_df, origin_pos, lpp)
        if raw_wide is not None and len(raw_wide) == len(origin_pos):
            wide_med = np.asarray(raw_wide, dtype=np.float64)

    cur_path = raw_ensemble_path.copy()
    hb = bundle["hybrid_blend"]
    if hb.get("enabled"):
        prior_vals = resolve_hybrid_prior_values(master_df, origin_pos, hb)
        if prior_vals is not None and len(prior_vals) == len(origin_pos):
            cur_path = apply_theta_hybrid_shift_to_path(
                cur_path,
                np.asarray(prior_vals, dtype=np.float64),
                hybrid_blend=hb,
                quantiles=q_levels,
                horizon=5,
                already_ordered=True,
            )

    fp = bundle["foundation_prior"]
    c2_med = np.full(len(origin_pos), np.nan, dtype=np.float64)
    if chronos_pipe is not None and "target_close" in master_df.columns:
        closes = pd.to_numeric(master_df["target_close"], errors="coerce").to_numpy(dtype=np.float64)
        fq = _predict_c2_cached(
            closes,
            master_df,
            origin_pos,
            context_len=int(fp.get("context_len", 252) or 252),
            chronos_pipe=chronos_pipe,
            memo=c2_memo,
        )
        if fq is not None:
            c2_med = fq[:, med_idx].copy()
            if fp.get("enabled"):
                cur_path = apply_foundation_prior_to_ordered_path(
                    cur_path,
                    fq,
                    foundation_prior=fp,
                    quantiles=q_levels,
                    horizon=5,
                )

    capped, _ = apply_weekly_median_cap_np(
        cur_path,
        weekly_median_cap=bundle["weekly_median_cap"],
        quantiles=q_levels,
        horizon=5,
        already_ordered=True,
    )
    wq_pre_cqr = aggregate_weekly_quantiles_np(capped[:, :5, :], median_idx=med_idx)
    rv20 = pd.to_numeric(master_df[WEEKLY_INTERVAL_CONDITIONING_FEATURE], errors="coerce").to_numpy(dtype=np.float64)[origin_pos]
    cqr_vol = resolve_cqr_vol_scale(
        master_df,
        origin_pos,
        har_gjr_params=bundle["har_gjr"],
        fallback_vol=rv20,
    )
    wq_post = apply_weekly_cqr(
        wq_pre_cqr,
        quantiles=q_levels,
        cqr_params=bundle["cqr_params"],
        realized_vol=cqr_vol,
    )
    return wq_post, cur_path, pure_med, wide_med, c2_med, cqr_vol, rv20


def _run_mutant_leakage_checks(cfg_base, chronos_pipe: Any, db_path: Path) -> tuple[float, Optional[float], float]:
    import numpy as np
    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import SessionLocal
    from app.models import PriceBar
    from app.price_utils import sanitize_close_spikes
    from deep_learning.calibration.foundation_prior import predict_chronos2_weekly_log_quantiles
    from deep_learning.calibration.volatility_stress import build_v2_vol_stress_features
    from deep_learning.data.feature_store import build_tft_dataframe

    mut_db = Path("/tmp/_tmp_mut_17y.db")
    shutil.copy2(db_path, mut_db)
    conn = sqlite3.connect(mut_db)
    conn.execute(
        "UPDATE price_bars SET close = close * 1.5, open = open * 1.5, high = high * 1.5, low = low * 1.5, adj_close = adj_close * 1.5 WHERE date > '2025-04-03T23:59:59'"
    )
    conn.commit()
    conn.close()

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["TFT_DATA_AS_OF"] = "2025-04-03T23:59:59Z"
    with SessionLocal() as s:
        df_clean, unk_c, _, _, _ = build_tft_dataframe(
            s, cfg_base, apply_mrmr=False, use_snapshot=False, drop_missing_target=True
        )

    mut_engine = create_engine(f"sqlite:///{mut_db.as_posix()}")
    MutSession = sessionmaker(bind=mut_engine)
    with MutSession() as sm:
        df_mut, _, _, _, _ = build_tft_dataframe(
            sm, cfg_base, apply_mrmr=False, use_snapshot=False, drop_missing_target=True
        )
    num_cols = [c for c in unk_c if c in df_mut.columns]
    max_feat_diff = float(np.max(np.abs(df_clean[num_cols].to_numpy() - df_mut[num_cols].to_numpy())))
    mut_engine.dispose()
    mut_db.unlink(missing_ok=True)

    # HAR-GJR V2 zero-leakage check: append mutated vs baseline future rows after 2025-04-03
    pos_cut = len(df_clean) - 1
    tail_a = df_clean.tail(25).copy()
    tail_a.index = pd.bdate_range(df_clean.index[-1] + pd.Timedelta(days=1), periods=len(tail_a))
    tail_b = tail_a.copy()
    for col in tail_b.select_dtypes(include=[np.number]).columns:
        if col != "time_idx":
            tail_b[col] = tail_b[col] * 1.50 - 0.10
    df_ext_a = pd.concat([df_clean, tail_a], axis=0)
    df_ext_b = pd.concat([df_clean, tail_b], axis=0)
    mat_a, _, _, anc_a = build_v2_vol_stress_features(df_ext_a)
    mat_b, _, _, anc_b = build_v2_vol_stress_features(df_ext_b)
    har_gjr_diff = float(
        max(
            float(np.max(np.abs(mat_a[pos_cut] - mat_b[pos_cut]))),
            float(abs(anc_a["ewma_094_var5"][pos_cut] - anc_b["ewma_094_var5"][pos_cut])),
        )
    )

    c2_diff: Optional[float] = None
    if chronos_pipe is not None:
        with SessionLocal() as s:
            rows = (
                s.query(PriceBar.date, PriceBar.close)
                .filter(PriceBar.symbol == "HG=F")
                .order_by(PriceBar.date.asc())
                .all()
            )
        dates = pd.to_datetime([pd.Timestamp(r.date).tz_localize(None) for r in rows])
        raw_close = pd.Series([float(r.close) for r in rows], index=dates, dtype=np.float64)
        clean_close = sanitize_close_spikes(raw_close, symbol="HG=F").to_numpy(dtype=np.float64)
        date_strs = np.asarray([d.strftime("%Y-%m-%d") for d in dates], dtype="<U10")
        cand = np.where(date_strs <= "2025-04-03")[0]
        idx_cut = int(cand[-1])
        q_orig = predict_chronos2_weekly_log_quantiles(
            clean_close, [idx_cut], horizon=5, context_len=252, pipeline=chronos_pipe, allow_runtime=True
        )
        mut_close = clean_close.copy()
        mut_close[idx_cut + 1 :] *= 1.50
        q_mut = predict_chronos2_weekly_log_quantiles(
            mut_close, [idx_cut], horizon=5, context_len=252, pipeline=chronos_pipe, allow_runtime=True
        )
        if q_orig is not None and q_mut is not None:
            c2_diff = float(np.max(np.abs(q_orig - q_mut)))

    print(
        f"[MUTANT ZERO-LEAKAGE CHECK @ 2025-04-03] features={max_feat_diff:.2e} | "
        f"har_gjr={har_gjr_diff:.2e} | chronos2={c2_diff}",
        flush=True,
    )
    return max_feat_diff, c2_diff, har_gjr_diff


def run_rt_indices(
    indices: list[int],
    cfg_base,
    chronos_pipe: Any,
    c2_memo: dict[str, Any],
    db_path: Path,
    *,
    run_mutant: bool,
) -> dict:
    import numpy as np
    import pandas as pd
    from pytorch_forecasting import TimeSeriesDataSet

    from app.db import SessionLocal
    from app.models import PriceBar
    from deep_learning.calibration.volatility_stress import predict_har_gjr_volatility_stress
    from deep_learning.data.dataset import create_eval_dataloader
    from deep_learning.data.future_frame import build_future_decoder_rows
    from deep_learning.inference.predictor import _resolve_weekly_signal_bands
    from deep_learning.training.trainer import _predict_quantiles_to_np

    with SessionLocal() as s:
        hg_rows = (
            s.query(PriceBar.date, PriceBar.close)
            .filter(PriceBar.symbol == "HG=F")
            .order_by(PriceBar.date.asc())
            .all()
        )
    hg_series = pd.Series(
        [float(r.close) for r in hg_rows],
        index=pd.to_datetime([pd.Timestamp(r.date).tz_localize(None) for r in hg_rows]),
    ).sort_index()

    max_feat_diff = None
    c2_mut_diff = None
    har_mut_diff = None
    if run_mutant:
        max_feat_diff, c2_mut_diff, har_mut_diff = _run_mutant_leakage_checks(cfg_base, chronos_pipe, db_path)

    rows_out: list[dict] = []
    for idx_ev in indices:
        req_date, category, desc = EVENT_CUTOFFS[idx_ev]
        t0 = time.perf_counter()
        cand = hg_series.index[hg_series.index <= pd.Timestamp(req_date)]
        anchor_ts = cand[-1]
        pos_anchor = int(hg_series.index.get_loc(anchor_ts))
        future_ts = hg_series.index[pos_anchor + 5]
        actual_5d = float(math.log(hg_series.iloc[pos_anchor + 5] / hg_series.iloc[pos_anchor]))
        cutoff_str = anchor_ts.strftime("%Y-%m-%d")

        with tempfile.TemporaryDirectory(prefix=f"rt_{cutoff_str}_", dir=str(DEFAULT_WORK_CWD)) as td:
            bundle = _train_and_calibrate_cutoff(
                cutoff_str, cfg_base, chronos_pipe, c2_memo, Path(td), db_path
            )
            m_df = bundle["master_df"]
            cfg = bundle["cfg"]
            ds_params = bundle["training_ds"].get_parameters()
            enc_len = int(ds_params["max_encoder_length"])

            history = m_df.tail(enc_len).copy()
            future = build_future_decoder_rows(history, 5, cfg)
            recent = pd.concat([history, future], axis=0)
            recent["time_idx"] = np.arange(len(recent))
            live_ds = TimeSeriesDataSet.from_parameters(ds_params, recent, predict=True, stop_randomization=True)
            live_dl = create_eval_dataloader(live_ds, cfg)

            raw_preds = [_predict_quantiles_to_np(m, live_dl, cfg, return_y=False, ordered=True) for m in bundle["models"]]
            ens_raw = np.mean(np.stack(raw_preds, axis=0), axis=0) if len(raw_preds) > 1 else raw_preds[0]

            origin_arr = np.asarray([len(m_df) - 1], dtype=int)
            wq_post, _cur_path, pure_med, wide_med, c2_med, _cqr_vol, _rv20 = _apply_stack_to_weekly_predictions(
                ens_raw, m_df, origin_arr, bundle, chronos_pipe, c2_memo
            )

            stress_out = predict_har_gjr_volatility_stress(m_df, bundle["har_gjr"], positions=origin_arr)
            hat_vol_5d = float(stress_out["hat_vol_5d"][0])
            regime = str(stress_out["regime"][0])
            p_shock = float(stress_out["p_shock"][0])

            q02, q10, q25, q50, q75, q90, q98 = [float(x) for x in wq_post[0]]
            pseudo_meta = {
                "metrics": {
                    "weekly_magnitude_ratio": bundle["val_mr"],
                    "weekly_directional_accuracy": bundle["val_da"],
                }
            }
            nb, _sb = _resolve_weekly_signal_bands(cfg.forecast, pseudo_meta)
            direction = "BULLISH" if q50 > nb else ("BEARISH" if q50 < -nb else "NEUTRAL")
            is_non_neutral = direction != "NEUTRAL"
            dir_hit = bool((q50 >= 0.0 and actual_5d >= 0.0) or (q50 < 0.0 and actual_5d < 0.0))
            hit80 = bool(q10 <= actual_5d <= q90)
            hit96 = bool(q02 <= actual_5d <= q98)

            dt = time.perf_counter() - t0
            row = {
                "idx": idx_ev,
                "cutoff": cutoff_str,
                "target_end": future_ts.strftime("%Y-%m-%d"),
                "category": category,
                "event": desc,
                "actual_5d": round(actual_5d, 5),
                "q50": round(q50, 5),
                "pure_tft": round(float(pure_med[0]), 5),
                "wide_ridge": round(float(wide_med[0]), 5),
                "chronos2": round(float(c2_med[0]), 5) if np.isfinite(c2_med[0]) else None,
                "hybrid_type": str(bundle["hybrid_blend"].get("prior_type", "none")),
                "hybrid_reason": str(bundle["hybrid_blend"].get("reason", "")),
                "w_tft": float(bundle["hybrid_blend"].get("w_tft", 1.0) or 1.0),
                "hybrid_w_prior": float(bundle["hybrid_blend"].get("w_prior", 0.0) or 0.0),
                "fnd_reason": str(bundle["foundation_prior"].get("reason", "")),
                "fnd_w": float(bundle["foundation_prior"].get("weight", 0.0) or 0.0),
                "cqr_method": str((bundle["cqr_params"] or {}).get("method", "")),
                "cqr_k80": round(float((bundle["cqr_params"] or {}).get("k_80", 1.0) or 1.0), 4),
                "har_enabled": bool((bundle["har_gjr"] or {}).get("enabled", False)),
                "q10": round(q10, 5),
                "q90": round(q90, 5),
                "q02": round(q02, 5),
                "q98": round(q98, 5),
                "direction": direction,
                "neutral_band": nb,
                "non_neutral": is_non_neutral,
                "dir_hit": dir_hit,
                "hit80": hit80,
                "hit96": hit96,
                "hat_vol_5d": round(hat_vol_5d, 5),
                "regime": regime,
                "p_shock": round(p_shock, 4),
                "n_seeds": len(bundle["models"]),
            }
            rows_out.append(row)
            c2s = f"{c2_med[0]*100:+5.2f}%" if np.isfinite(c2_med[0]) else "  n/a"
            print(
                f"  [RT idx={idx_ev:2d}] {cutoff_str} ({category:9s}) | "
                f"q50={q50*100:+6.2f}% ({direction:7s}, nb={nb*100:.2f}%) | "
                f"pure={pure_med[0]*100:+5.2f}% wide={wide_med[0]*100:+5.2f}% c2={c2s} "
                f"(wp={row['hybrid_w_prior']:.2f} wf={row['fnd_w']:.2f} {row['hybrid_reason']}/{row['fnd_reason']}) | "
                f"act={actual_5d*100:+6.2f}% | HitDir={dir_hit} Hit80={hit80} [{regime} v5={hat_vol_5d*100:.2f}%] ({dt:.1f}s)",
                flush=True,
            )
            del bundle, raw_preds, ens_raw, live_ds, live_dl
            _cleanup_mem()

    return {
        "kind": "rt",
        "max_leakage_diff": max_feat_diff,
        "chronos2_mutant_diff": c2_mut_diff,
        "har_gjr_mutant_diff": har_mut_diff,
        "events": rows_out,
    }


def run_fold_indices(
    fold_indices: list[int],
    cfg_base,
    chronos_pipe: Any,
    c2_memo: dict[str, Any],
    db_path: Path,
) -> dict:
    import numpy as np
    import pandas as pd
    from pytorch_forecasting import TimeSeriesDataSet

    from app.db import SessionLocal
    from app.quality_gate import evaluate_quality_gate_v2
    from deep_learning.calibration.hybrid import compute_causal_theta_5d_series
    from deep_learning.calibration.volatility_stress import predict_har_gjr_volatility_stress
    from deep_learning.data.dataset import create_eval_dataloader
    from deep_learning.data.feature_store import build_tft_dataframe
    from deep_learning.inference.predictor import _resolve_weekly_signal_bands
    from deep_learning.training.metrics import cumulative_horizon
    from deep_learning.training.trainer import _compute_test_metrics_from_quantiles, _predict_quantiles_to_np

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["TFT_DATA_AS_OF"] = "2026-11-28T23:59:59Z"
    cfg_full = replace(
        cfg_base,
        training=replace(cfg_base.training, lookback_days=6500),
    )
    with SessionLocal() as s:
        full_df, _, _, _, _ = build_tft_dataframe(
            s, cfg_full, apply_mrmr=False, use_snapshot=False, drop_missing_target=True
        )

    target_close = pd.to_numeric(full_df["target_close"], errors="coerce").to_numpy(dtype=np.float64)
    true_5d = np.full(len(full_df), np.nan, dtype=np.float64)
    true_5d[:-5] = np.log(target_close[5:] / target_close[:-5])
    valid_idx = np.where(np.isfinite(true_5d))[0]
    oos_2000_pos = valid_idx[-2000:]
    assert len(oos_2000_pos) == 2000

    theta_ser = compute_causal_theta_5d_series(full_df["target_close"], horizon=5)
    q_levels = tuple(cfg_base.model.quantiles)
    med_idx = len(q_levels) // 2

    folds_out: list[dict] = []
    for k in fold_indices:
        t0 = time.perf_counter()
        f_pos = oos_2000_pos[k * 250 : (k + 1) * 250]
        cut_pos_in_full = int(f_pos[0]) - 1
        cutoff_str = full_df.index[cut_pos_in_full].strftime("%Y-%m-%d")
        f_start_str = full_df.index[f_pos[0]].strftime("%Y-%m-%d")
        f_end_str = full_df.index[f_pos[-1]].strftime("%Y-%m-%d")

        with tempfile.TemporaryDirectory(prefix=f"fold{k}_", dir=str(DEFAULT_WORK_CWD)) as td:
            bundle = _train_and_calibrate_cutoff(
                cutoff_str, cfg_base, chronos_pipe, c2_memo, Path(td), db_path
            )
            cut_df = bundle["master_df"]
            cfg = bundle["cfg"]
            ds_params = bundle["training_ds"].get_parameters()
            enc_len = int(ds_params["max_encoder_length"])

            needed_cols = list(dict.fromkeys(list(cut_df.columns)))
            slice_start = int(f_pos[0]) - enc_len + 1
            slice_end = int(f_pos[-1]) + 5 + 1
            eval_sub = full_df.iloc[slice_start:slice_end][needed_cols].copy()
            t_close_sub = pd.to_numeric(eval_sub["target_close"], errors="coerce").to_numpy(dtype=np.float64)
            eval_sub["target_5d_log_return"] = np.nan
            eval_sub.iloc[:-5, eval_sub.columns.get_loc("target_5d_log_return")] = np.log(
                t_close_sub[5:] / t_close_sub[:-5]
            )
            eval_sub = eval_sub.fillna(0.0)
            eval_sub["time_idx"] = np.arange(len(eval_sub)) + 10000

            test_ds = TimeSeriesDataSet.from_parameters(
                ds_params,
                eval_sub,
                stop_randomization=True,
                predict=False,
            )
            test_dl = create_eval_dataloader(test_ds, cfg)
            preds_raw = []
            y_actual_path = None
            for i, m in enumerate(bundle["models"]):
                if i == 0:
                    p, y_actual_path = _predict_quantiles_to_np(m, test_dl, cfg, return_y=True, ordered=True)
                else:
                    p = _predict_quantiles_to_np(m, test_dl, cfg, return_y=False, ordered=True)
                preds_raw.append(p)
            ens_raw = np.mean(np.stack(preds_raw, axis=0), axis=0) if len(preds_raw) > 1 else preds_raw[0]
            assert len(ens_raw) == 250, f"Fold {k} expected 250 test origins, got {len(ens_raw)}"

            wq_post, cur_path, pure_med, wide_med, c2_med, cqr_vol, rv20_full = _apply_stack_to_weekly_predictions(
                ens_raw, full_df, f_pos, bundle, chronos_pipe, c2_memo
            )
            y_w = cumulative_horizon(y_actual_path[:250], horizon=5)
            assert np.allclose(y_w, true_5d[f_pos], atol=1e-4), f"Fold {k} 5D target alignment mismatch!"

            emp_y = pd.to_numeric(cut_df["target_5d_log_return"].iloc[:-5], errors="coerce").to_numpy(dtype=np.float64)
            emp_y = emp_y[np.isfinite(emp_y)]
            emp_q_vec = np.quantile(emp_y, list(q_levels)).astype(np.float64)

            stress_full = predict_har_gjr_volatility_stress(full_df, bundle["har_gjr"], positions=f_pos)

            tm = _compute_test_metrics_from_quantiles(
                y_actual_path[:250],
                cur_path,
                cfg,
                weekly_cqr_params=bundle["cqr_params"],
                realized_vol=cqr_vol,
                empirical_train_weekly=emp_y,
                already_ordered=True,
            )
            qg = evaluate_quality_gate_v2(tm)

            pseudo_meta = {
                "metrics": {
                    "weekly_magnitude_ratio": bundle["val_mr"],
                    "weekly_directional_accuracy": bundle["val_da"],
                }
            }
            nb, _ = _resolve_weekly_signal_bands(cfg.forecast, pseudo_meta)
            q50 = wq_post[:, med_idx]
            theta_fold = pd.to_numeric(theta_ser.iloc[f_pos], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

            dt = time.perf_counter() - t0
            rep = {
                "fold": k,
                "cutoff": cutoff_str,
                "start": f_start_str,
                "end": f_end_str,
                "passed": qg.passed,
                "score": round(qg.quality_score, 2),
                "blocking_reasons": qg.blocking_reasons,
                "da": round(tm["weekly_directional_accuracy"], 4),
                "noov_da": round(tm["weekly_non_overlapping_da"], 4),
                "sh_hac": round(tm["weekly_sharpe_ratio_hac"], 4),
                "noov_sh": round(tm["weekly_non_overlapping_sharpe"], 4),
                "mae0": round(tm["weekly_mae_vs_naive_zero"], 4),
                "mr": round(tm["weekly_magnitude_ratio"], 4),
                "med_abs_q50": round(float(np.median(np.abs(q50))), 5),
                "pos_rate": round(float(tm.get("weekly_pred_positive_rate", 0.5) or 0.5), 4),
                "mz_beta": round(float(tm.get("weekly_mz_beta", 0.0) or 0.0), 4),
                "pi80": round(float(tm.get("weekly_pi80_coverage", 0.0) or 0.0), 4),
                "pi96": round(float(tm.get("weekly_pi96_coverage", 0.0) or 0.0), 4),
                "w80_r": round(float(tm.get("weekly_pi80_width_ratio", 0.0) or 0.0), 4),
                "crps_skill": round(float(tm.get("weekly_crps_skill", 0.0) or 0.0), 4),
                "qcross": round(float(tm.get("weekly_quantile_crossing_rate", 0.0) or 0.0), 4),
                "hybrid_type": str(bundle["hybrid_blend"].get("prior_type", "none")),
                "hybrid_reason": str(bundle["hybrid_blend"].get("reason", "")),
                "w_tft": float(bundle["hybrid_blend"].get("w_tft", 1.0) or 1.0),
                "w_prior": float(bundle["hybrid_blend"].get("w_prior", 0.0) or 0.0),
                "fnd_reason": str(bundle["foundation_prior"].get("reason", "")),
                "w_fnd": float(bundle["foundation_prior"].get("weight", 0.0) or 0.0),
                "cqr_method": str((bundle["cqr_params"] or {}).get("method", "")),
                "cqr_k80": round(float((bundle["cqr_params"] or {}).get("k_80", 1.0) or 1.0), 4),
                "har_enabled": bool((bundle["har_gjr"] or {}).get("enabled", False)),
                "val_da": round(float(bundle["val_da"]), 4),
                "val_mr": round(float(bundle["val_mr"]), 4),
                "neutral_pct": round(float(1.0 - np.mean(np.abs(q50) > nb)), 4),
                "n_seeds": len(bundle["models"]),
            }
            print(
                f"  Fold {k} ({f_start_str}..{f_end_str}): Gate={'PASS' if qg.passed else 'FAIL'} "
                f"score={qg.quality_score:.1f} | DA={rep['da']:.3f} ShHAC={rep['sh_hac']:+.3f} "
                f"MAE/0={rep['mae0']:.4f} med|q50|={rep['med_abs_q50']*100:.2f}% MR={rep['mr']:.3f} "
                f"PI80={rep['pi80']:.3f} Neut={rep['neutral_pct']*100:.1f}% "
                f"wp={rep['w_prior']:.2f}({rep['hybrid_reason']}) wf={rep['w_fnd']:.2f}({rep['fnd_reason']}) "
                f"har={rep['har_enabled']} seeds={rep['n_seeds']} ({dt:.1f}s)",
                flush=True,
            )
            folds_out.append(
                {
                    "report": rep,
                    "arrays": {
                        "y_w": y_w.tolist(),
                        "wq_post": wq_post.tolist(),
                        "pure_med": pure_med.tolist(),
                        "wide_med": wide_med.tolist(),
                        "c2_med": np.where(np.isfinite(c2_med), c2_med, 0.0).tolist(),
                        "theta_pred": theta_fold.tolist(),
                        "rv20": rv20_full.tolist(),
                        "hat_vol_5d": stress_full["hat_vol_5d"].tolist(),
                        "risk_budget_mult": stress_full["risk_budget_mult"].tolist(),
                        "emp_q_vec": emp_q_vec.tolist(),
                        "non_neutral_mask": (np.abs(q50) > nb).astype(int).tolist(),
                    },
                }
            )
            del bundle, preds_raw, ens_raw, test_ds, test_dl, eval_sub
            _cleanup_mem()

    return {"kind": "fold", "folds": folds_out}


def _circular_block_bootstrap_pvalue(
    diff, *, block_len: int = 5, n_boot: int = 2000, seed: int = 42
) -> float:
    import numpy as np

    arr = np.asarray(diff, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 10 or np.std(arr) <= 1e-12:
        return 1.0
    obs = abs(float(np.mean(arr)))
    centered = arr - float(np.mean(arr))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    hits = 0
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n] % n
        if abs(float(np.mean(centered[idx]))) >= obs:
            hits += 1
    return float((hits + 1) / (n_boot + 1))


def _christoffersen_cc_pvalue(hits, alpha_cov: float = 0.80) -> float:
    import numpy as np
    from scipy.stats import chi2

    h = np.asarray(hits, dtype=int).reshape(-1)
    if len(h) < 20:
        return 1.0
    n = len(h)
    x = int(h.sum())
    p_hat = np.clip(x / n, 1e-6, 1.0 - 1e-6)
    lr_uc = -2.0 * (
        (x * math.log(alpha_cov) + (n - x) * math.log(1.0 - alpha_cov))
        - (x * math.log(p_hat) + (n - x) * math.log(1.0 - p_hat))
    )
    h0, h1 = h[:-1], h[1:]
    n00 = int(((h0 == 0) & (h1 == 0)).sum())
    n01 = int(((h0 == 0) & (h1 == 1)).sum())
    n10 = int(((h0 == 1) & (h1 == 0)).sum())
    n11 = int(((h0 == 1) & (h1 == 1)).sum())
    pi0 = (n01 + 1e-6) / max(n00 + n01 + 2e-6, 1e-6)
    pi1 = (n11 + 1e-6) / max(n10 + n11 + 2e-6, 1e-6)
    pi = ((n01 + n11) + 1e-6) / max(n00 + n01 + n10 + n11 + 2e-6, 1e-6)
    ll_ind = (n01 + n11) * math.log(pi) + (n00 + n10) * math.log(1.0 - pi)
    ll_markov = (
        n01 * math.log(pi0)
        + n00 * math.log(1.0 - pi0)
        + n11 * math.log(pi1)
        + n10 * math.log(1.0 - pi1)
    )
    lr_ind = max(0.0, -2.0 * (ll_ind - ll_markov))
    return float(1.0 - chi2.cdf(max(0.0, lr_uc) + lr_ind, df=2))


def _winkler_score(y, lo, hi, alpha: float) -> float:
    import numpy as np

    width = np.maximum(hi - lo, 0.0)
    pen_lo = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    pen_hi = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return float(np.mean(width + pen_lo + pen_hi))


def _fz0_score(y, q_alpha, es_alpha, alpha: float = 0.10) -> float:
    import numpy as np

    hit = (y <= q_alpha).astype(np.float64)
    es = np.minimum(es_alpha, -1e-4)
    term1 = (hit * (q_alpha - y)) / (alpha * (-es))
    term2 = (q_alpha - es) / (-es)
    term3 = np.log(-es) - 1.0
    return float(-np.mean(term1 - term2 - term3))


def _portfolio_stats(noov_actual, weights, bps_cost: float) -> dict:
    import numpy as np

    r = np.asarray(noov_actual, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    dw = np.abs(np.diff(np.concatenate([[0.0], w])))
    net = w * r - dw * (bps_cost * 1e-4)
    mu = float(np.mean(net))
    sd = float(np.std(net, ddof=1)) if len(net) > 1 else 1e-8
    sr = float(mu / max(sd, 1e-8) * math.sqrt(52.0))
    down = np.minimum(net, 0.0)
    ds_sd = float(math.sqrt(np.mean(down * down))) if len(net) else 1e-8
    sortino = float(mu / max(ds_sd, 1e-8) * math.sqrt(52.0))
    eq = np.exp(np.cumsum(net))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    mdd = float(np.min(dd))
    years = len(net) / 52.0
    cagr = float(eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    calmar = float(cagr / max(abs(mdd), 1e-8))
    return {
        "sharpe": round(sr, 4),
        "sortino": round(sortino, 4),
        "cagr": round(cagr, 4),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 4),
    }


def aggregate_shards(shard_payloads: list[dict], output_path: Path) -> dict:
    import numpy as np

    from app.eval_metrics import crps_skill, mincer_zarnowitz_diagnostics
    from deep_learning.config import get_tft_config
    from deep_learning.training.metrics import (
        directional_accuracy,
        sharpe_ratio,
        sharpe_ratio_hac,
    )

    cfg_base = get_tft_config()
    q_levels = tuple(cfg_base.model.quantiles)
    med_idx = len(q_levels) // 2

    all_events: list[dict] = []
    max_leak_diff: Optional[float] = None
    c2_mut_diff: Optional[float] = None
    har_mut_diff: Optional[float] = None
    all_folds: list[dict] = []

    for payload in shard_payloads:
        if payload.get("kind") == "rt":
            if payload.get("max_leakage_diff") is not None:
                max_leak_diff = float(payload["max_leakage_diff"])
            if payload.get("chronos2_mutant_diff") is not None:
                c2_mut_diff = float(payload["chronos2_mutant_diff"])
            if payload.get("har_gjr_mutant_diff") is not None:
                har_mut_diff = float(payload["har_gjr_mutant_diff"])
            all_events.extend(payload.get("events") or [])
        elif payload.get("kind") == "fold":
            all_folds.extend(payload.get("folds") or [])

    all_events = sorted(all_events, key=lambda r: int(r["idx"]))
    all_folds = sorted(all_folds, key=lambda f: int(f["report"]["fold"]))

    assert len(all_events) == 18, f"Expected 18 RT events, got {len(all_events)}"
    assert len(all_folds) == 8, f"Expected 8 folds, got {len(all_folds)}"

    dir_rows = [r for r in all_events if r["category"] != "Calm"]
    active_dir_rows = [r for r in dir_rows if r["non_neutral"]]
    rt_summary = {
        "max_leakage_diff": max_leak_diff,
        "chronos2_mutant_diff": c2_mut_diff,
        "har_gjr_mutant_diff": har_mut_diff,
        "n_total": len(all_events),
        "n_directional": len(dir_rows),
        "directional_hit_count": sum(1 for r in dir_rows if r["dir_hit"]),
        "directional_hit_rate": round(sum(1 for r in dir_rows if r["dir_hit"]) / max(len(dir_rows), 1), 4),
        "non_neutral_count": len(active_dir_rows),
        "neutral_rate_directional": round(1.0 - len(active_dir_rows) / max(len(dir_rows), 1), 4),
        "active_call_hit_rate": round(
            sum(1 for r in active_dir_rows if r["dir_hit"]) / max(len(active_dir_rows), 1), 4
        )
        if active_dir_rows
        else 0.0,
        "median_abs_q50_directional": round(float(np.median([abs(r["q50"]) for r in dir_rows])), 5),
        "pi80_hit_rate_all": round(sum(1 for r in all_events if r["hit80"]) / len(all_events), 4),
        "pi96_hit_rate_all": round(sum(1 for r in all_events if r["hit96"]) / len(all_events), 4),
        "calm_ok": all(r["hit80"] and r["regime"] == "CALM" for r in all_events if r["category"] == "Calm"),
        "crisis_aftermath_ok": all(
            r["regime"] in ("ELEVATED", "HIGH_STRESS")
            for r in all_events
            if r["cutoff"] in ("2020-03-19", "2025-04-08")
        ),
    }

    fold_reports = [f["report"] for f in all_folds]
    y_all = np.concatenate([np.asarray(f["arrays"]["y_w"], dtype=np.float64) for f in all_folds])
    wq_all = np.vstack([np.asarray(f["arrays"]["wq_post"], dtype=np.float64) for f in all_folds])
    pure_all = np.concatenate([np.asarray(f["arrays"]["pure_med"], dtype=np.float64) for f in all_folds])
    wide_all = np.concatenate([np.asarray(f["arrays"]["wide_med"], dtype=np.float64) for f in all_folds])
    c2_all = np.concatenate([np.asarray(f["arrays"]["c2_med"], dtype=np.float64) for f in all_folds])
    theta_all = np.concatenate([np.asarray(f["arrays"]["theta_pred"], dtype=np.float64) for f in all_folds])
    rv20_all = np.concatenate([np.asarray(f["arrays"]["rv20"], dtype=np.float64) for f in all_folds])
    hat_v5_all = np.concatenate([np.asarray(f["arrays"]["hat_vol_5d"], dtype=np.float64) for f in all_folds])
    rb_all = np.concatenate([np.asarray(f["arrays"]["risk_budget_mult"], dtype=np.float64) for f in all_folds])
    emp_q_all = np.vstack(
        [np.repeat(np.asarray(f["arrays"]["emp_q_vec"], dtype=np.float64).reshape(1, -1), 250, axis=0) for f in all_folds]
    )
    nn_mask = np.concatenate([np.asarray(f["arrays"]["non_neutral_mask"], dtype=bool) for f in all_folds])

    q50_all = wq_all[:, med_idx]
    q10_all = wq_all[:, 1]
    q90_all = wq_all[:, 5]
    q02_all = wq_all[:, 0]
    q98_all = wq_all[:, 6]
    f03_mask = np.abs(q50_all) > 0.003
    f05_mask = np.abs(q50_all) > 0.005

    y_noov = y_all[::5]
    q50_noov = q50_all[::5]
    strat_all = np.sign(q50_all) * y_all
    strat_noov = np.sign(q50_noov) * y_noov
    y_mod = y_all[1250:]
    q50_mod = q50_all[1250:]

    gate_passes = sum(1 for r in fold_reports if r["passed"])
    pooled_da = float(directional_accuracy(y_all, q50_all))
    noov_da = float(directional_accuracy(y_noov, q50_noov))
    pooled_sh_hac = float(sharpe_ratio_hac(strat_all, annualisation=52.0, max_lag=4))
    noov_sh = float(sharpe_ratio(strat_noov, annualisation=52.0))
    mod_da = float(directional_accuracy(y_mod, q50_mod))
    mod_sh_hac = float(sharpe_ratio_hac(np.sign(q50_mod) * y_mod, annualisation=52.0, max_lag=4))
    naive_mae = float(np.mean(np.abs(y_all)))
    pooled_mae0 = float(np.mean(np.abs(y_all - q50_all)) / max(naive_mae, 1e-8))
    mod_mae0 = float(np.mean(np.abs(y_mod - q50_mod)) / max(float(np.mean(np.abs(y_mod))), 1e-8))

    theta_sh_hac = float(sharpe_ratio_hac(np.sign(theta_all) * y_all, annualisation=52.0, max_lag=4))
    theta_mae0 = float(np.mean(np.abs(y_all - theta_all)) / max(naive_mae, 1e-8))
    c2_sh_hac = float(sharpe_ratio_hac(np.sign(c2_all) * y_all, annualisation=52.0, max_lag=4))
    c2_mae0 = float(np.mean(np.abs(y_all - c2_all)) / max(naive_mae, 1e-8))

    p_sh_vs_theta = _circular_block_bootstrap_pvalue(strat_all - np.sign(theta_all) * y_all, block_len=5)
    p_ae_vs_zero = _circular_block_bootstrap_pvalue(np.abs(y_all) - np.abs(y_all - q50_all), block_len=5)
    p_ae_vs_theta = _circular_block_bootstrap_pvalue(np.abs(y_all - theta_all) - np.abs(y_all - q50_all), block_len=5)

    abs_q50 = np.abs(q50_all)
    med_abs_q50 = float(np.median(abs_q50))
    mean_abs_q50 = float(np.mean(abs_q50))
    p90_abs_q50 = float(np.quantile(abs_q50, 0.90))
    weekly_mr = float(np.std(q50_all) / max(float(np.std(y_all)), 1e-8))
    _a, mz_beta, _r2 = mincer_zarnowitz_diagnostics(y_all, q50_all)
    p50_thr = float(np.median(abs_q50))
    p75_thr = float(np.quantile(abs_q50, 0.75))

    def _bucket_stats(mask) -> dict:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return {"n": 0, "da": 0.0, "sh_hac": 0.0}
        return {
            "n": int(m.sum()),
            "pct": round(float(m.mean()), 4),
            "da": round(float(directional_accuracy(y_all[m], q50_all[m])), 4),
            "sh_hac": round(float(sharpe_ratio_hac(np.sign(q50_all[m]) * y_all[m], annualisation=52.0, max_lag=4)), 4),
        }

    hits80_all = (y_all >= q10_all) & (y_all <= q90_all)
    hits96_all = (y_all >= q02_all) & (y_all <= q98_all)
    pi80_cov = float(np.mean(hits80_all))
    pi96_cov = float(np.mean(hits96_all))
    w80 = _winkler_score(y_all, q10_all, q90_all, alpha=0.20)
    crps_sk = float(crps_skill(y_all, wq_all, emp_q_all, q_levels))
    es10 = 0.5 * (q02_all + q10_all)
    fz0 = _fz0_score(y_all, q10_all, es10, alpha=0.10)
    cc_p_noov = _christoffersen_cc_pvalue(hits80_all[::5], alpha_cov=0.80)
    frtb_breaches_98 = int(np.sum(y_noov < q02_all[::5]))
    frtb_zone = "GREEN" if frtb_breaches_98 <= 16 else ("AMBER" if frtb_breaches_98 <= 24 else "RED")
    rv20_q75 = float(np.quantile(rv20_all, 0.75))
    hiv_mask = rv20_all >= rv20_q75
    t4_mask = np.abs(y_all) >= 0.04
    qcross = float(np.mean(np.any(np.diff(wq_all, axis=1) < -1e-7, axis=1)))

    sign_noov = np.sign(q50_noov)
    hat_vol5_noov = hat_v5_all[::5]
    rb_noov = rb_all[::5]
    med_vol5 = float(np.median(hat_vol5_noov))
    vol_w = sign_noov * np.clip(med_vol5 / np.maximum(hat_vol5_noov, 1e-4), 0.35, 1.8) * rb_noov
    med_abs_noov = max(float(np.median(np.abs(q50_noov))), 1e-4) if len(q50_noov) else 1e-4
    conv_w = np.tanh(q50_noov / med_abs_noov) * np.clip(med_vol5 / np.maximum(hat_vol5_noov, 1e-4), 0.35, 1.8) * rb_noov

    s1_summary = {
        "pillar1_directional_and_gates": {
            "fold_gates_passed": f"{gate_passes}/8",
            "fold_gates_passed_count": gate_passes,
            "pooled_da": round(pooled_da, 4),
            "noov_da": round(noov_da, 4),
            "pooled_sharpe_hac": round(pooled_sh_hac, 4),
            "noov_sharpe": round(noov_sh, 4),
            "modern_da": round(mod_da, 4),
            "modern_sharpe_hac": round(mod_sh_hac, 4),
            "pooled_mae0": round(pooled_mae0, 4),
            "modern_mae0": round(mod_mae0, 4),
            "p_sharpe_vs_theta": round(p_sh_vs_theta, 4),
            "p_ae_vs_zero": round(p_ae_vs_zero, 4),
            "p_ae_vs_theta": round(p_ae_vs_theta, 4),
        },
        "baselines_2000d": {
            "pure_tft_da": round(float(directional_accuracy(y_all, pure_all)), 4),
            "pure_tft_sh_hac": round(float(sharpe_ratio_hac(np.sign(pure_all) * y_all, annualisation=52.0, max_lag=4)), 4),
            "pure_tft_mae0": round(float(np.mean(np.abs(y_all - pure_all)) / max(naive_mae, 1e-8)), 4),
            "pure_tft_med_abs": round(float(np.median(np.abs(pure_all))), 5),
            "wide_ridge_da": round(float(directional_accuracy(y_all, wide_all)), 4),
            "wide_ridge_sh_hac": round(float(sharpe_ratio_hac(np.sign(wide_all) * y_all, annualisation=52.0, max_lag=4)), 4),
            "wide_ridge_mae0": round(float(np.mean(np.abs(y_all - wide_all)) / max(naive_mae, 1e-8)), 4),
            "wide_ridge_med_abs": round(float(np.median(np.abs(wide_all))), 5),
            "theta_126d_da": round(float(directional_accuracy(y_all, theta_all)), 4),
            "theta_126d_sh_hac": round(theta_sh_hac, 4),
            "theta_126d_mae0": round(theta_mae0, 4),
            "chronos2_zs_da": round(float(directional_accuracy(y_all, c2_all)), 4),
            "chronos2_zs_sh_hac": round(c2_sh_hac, 4),
            "chronos2_zs_mae0": round(c2_mae0, 4),
            "chronos2_zs_med_abs": round(float(np.median(np.abs(c2_all))), 5),
        },
        "pillar2_amplitude_and_neutrality": {
            "med_abs_q50": round(med_abs_q50, 5),
            "mean_abs_q50": round(mean_abs_q50, 5),
            "p90_abs_q50": round(p90_abs_q50, 5),
            "weekly_mr": round(weekly_mr, 4),
            "pred_pos_rate": round(float(np.mean(q50_all > 0.0)), 4),
            "actual_pos_rate": round(float(np.mean(y_all > 0.0)), 4),
            "mz_beta": round(float(mz_beta), 4),
            "neutral_rate_adaptive": round(float(1.0 - np.mean(nn_mask)), 4),
            "neutral_rate_fixed_030pct": round(float(1.0 - np.mean(f03_mask)), 4),
            "neutral_rate_fixed_050pct": round(float(1.0 - np.mean(f05_mask)), 4),
            "bucket_lt_030": _bucket_stats(abs_q50 < 0.003),
            "bucket_030_075": _bucket_stats((abs_q50 >= 0.003) & (abs_q50 < 0.0075)),
            "bucket_ge_075": _bucket_stats(abs_q50 >= 0.0075),
            "bucket_lt_p50": _bucket_stats(abs_q50 < p50_thr),
            "bucket_ge_p75": _bucket_stats(abs_q50 >= p75_thr),
        },
        "pillar3_risk_cone_and_regulatory": {
            "pi80_coverage": round(pi80_cov, 4),
            "winkler_80": round(w80, 5),
            "pi96_coverage": round(pi96_cov, 4),
            "crps_skill": round(crps_sk, 4),
            "fz0_score": round(fz0, 4),
            "cc_p_noov": round(cc_p_noov, 4),
            "frtb_98_breaches_400": frtb_breaches_98,
            "frtb_zone": frtb_zone,
            "hiv_pi80": round(float(np.mean(hits80_all[hiv_mask])), 4),
            "t4_pi80": round(float(np.mean(hits80_all[t4_mask])), 4) if t4_mask.any() else 0.0,
            "qcross": round(qcross, 6),
        },
        "pillar4_portfolio_400_noov": {
            "unscaled_sign_4bp": _portfolio_stats(y_noov, sign_noov, 4.0),
            "vol_budget_4bp": _portfolio_stats(y_noov, vol_w, 4.0),
            "vol_budget_8bp": _portfolio_stats(y_noov, vol_w, 8.0),
            "conviction_vol_budget_4bp": _portfolio_stats(y_noov, conv_w, 4.0),
            "conviction_vol_budget_8bp": _portfolio_stats(y_noov, conv_w, 8.0),
        },
    }

    combined = {
        "config": {
            "mrmr_top_k": cfg_base.feature_store.mrmr_top_k,
            "hidden_size": cfg_base.model.hidden_size,
            "lambda_drift_prior": cfg_base.weekly_loss.lambda_drift_prior,
            "foundation_weight": cfg_base.foundation_prior.weight,
        },
        "suite2_realtime": {"summary": rt_summary, "events": all_events},
        "suite1_8fold": {"summary": s1_summary, "folds": fold_reports},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("=== SUITE 2 SUMMARY ===", flush=True)
    print(json.dumps(rt_summary, indent=2), flush=True)
    print("=== SUITE 1 SUMMARY ===", flush=True)
    print(json.dumps(s1_summary, indent=2), flush=True)
    print("=== PER-FOLD SUMMARY ===", flush=True)
    print(json.dumps(fold_reports, indent=2), flush=True)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="15Y Real-Time Cutoffs & 8-Fold Benchmark Audit")
    parser.add_argument("--mode", choices=("shard", "aggregate", "full"), required=True)
    parser.add_argument(
        "--shard",
        choices=("rt_0", "rt_1", "rt_2", "fold_0", "fold_1", "fold_2", "fold_3"),
        default="",
    )
    parser.add_argument("--input-dir", default="/tmp/audit_shards")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "aggregate":
        in_dir = Path(args.input_dir)
        files = sorted(in_dir.rglob("*.json"))
        payloads = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        print(f"Loaded {len(payloads)} shard JSON files from {in_dir}", flush=True)
        aggregate_shards(payloads, out_path)
        return 0

    _setup_env(DEFAULT_DB_PATH)
    _seed_17y_db(DEFAULT_DB_PATH)

    from deep_learning.calibration.foundation_prior import load_chronos2_pipeline
    from deep_learning.config import get_tft_config

    cfg_base = get_tft_config()
    print("Loading Chronos-2 pipeline once...", flush=True)
    c2_pipe = load_chronos2_pipeline(cfg_base.foundation_prior.model_id)
    c2_memo: dict[str, Any] = {}

    shard_map = {
        "rt_0": ("rt", list(range(0, 6)), True),
        "rt_1": ("rt", list(range(6, 12)), False),
        "rt_2": ("rt", list(range(12, 18)), False),
        "fold_0": ("fold", [0, 1], False),
        "fold_1": ("fold", [2, 3], False),
        "fold_2": ("fold", [4, 5], False),
        "fold_3": ("fold", [6, 7], False),
    }

    if args.mode == "shard":
        if args.shard not in shard_map:
            raise ValueError(f"Unknown shard: {args.shard}")
        kind, idxs, run_mut = shard_map[args.shard]
        if kind == "rt":
            payload = run_rt_indices(idxs, cfg_base, c2_pipe, c2_memo, DEFAULT_DB_PATH, run_mutant=run_mut)
        else:
            payload = run_fold_indices(idxs, cfg_base, c2_pipe, c2_memo, DEFAULT_DB_PATH)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved shard {args.shard} -> {out_path}", flush=True)
        return 0

    # --mode full
    shards = [
        run_rt_indices(list(range(0, 18)), cfg_base, c2_pipe, c2_memo, DEFAULT_DB_PATH, run_mutant=True),
        run_fold_indices(list(range(0, 8)), cfg_base, c2_pipe, c2_memo, DEFAULT_DB_PATH),
    ]
    aggregate_shards(shards, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
