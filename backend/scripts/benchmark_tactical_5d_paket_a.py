"""Zero-Leakage Head-to-Head Benchmark: Old (q50 + Symmetric CQR) vs Paket A.

Evaluates on 17.5 years of COMEX copper (HG=F) + active macro/miner/FX panel:
  - Check 0: Mutant Zero-Leakage Verification at 2025-04-03 (feature_store + har_gjr + tactical_5d == 0.0)
  - Suite A: Random 10 Non-Overlapping Weeks (zero-leakage cutoffs, full per-week printout)
  - Suite B: 18 Historical Regime Cutoffs (2014-2026)
  - Suite C: Full 8-Fold Expanding Walk-Forward (2,000 OOS days / 400 non-overlapping weeks)
"""

from __future__ import annotations

import argparse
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

import numpy as np
import pandas as pd
from scipy import stats

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_TMP_DIR = Path(tempfile.gettempdir()) / "coppermind_paket_a_bench"
DEFAULT_DB_PATH = DEFAULT_TMP_DIR / "bench_17y.db"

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

QUANTILES: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)


def _seed_17y_db(db_path: Path, *, refresh: bool = False) -> None:
    import yfinance as yf
    from sqlalchemy import func

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    from app.db import SessionLocal, init_db
    from app.models import PriceBar
    from app.price_utils import is_weekend_bar

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and not refresh:
        try:
            init_db()
            with SessionLocal() as s:
                n_hg = s.query(func.count(PriceBar.id)).filter(PriceBar.symbol == "HG=F").scalar()
            if n_hg and int(n_hg) >= 3500:
                print(f"Reusing existing SQLite DB at {db_path} (HG=F={n_hg} bars)", flush=True)
                return
        except Exception:
            pass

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
    print(f"Seeded {db_path}: total_bars={total_inserted}, HG=F={n_hg}", flush=True)


def _run_mutant_leakage_checks(cfg_base, db_path: Path) -> dict[str, float]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import SessionLocal
    from deep_learning.calibration.tactical_5d import build_tactical_5d_features
    from deep_learning.calibration.volatility_stress import build_v2_vol_stress_features
    from deep_learning.data.feature_store import build_tft_dataframe
    from deep_learning.data.physical_feeds import (
        PHYSICAL_5D_FEATURE_NAMES,
        fetch_cftc_copper_cot,
        fetch_westmetall_lme_copper,
    )

    lme_clean = fetch_westmetall_lme_copper(start_year=2009)
    cot_clean = fetch_cftc_copper_cot(limit=3000)
    cut_ts = pd.Timestamp("2025-04-03")
    lme_mut = lme_clean.copy()
    if not lme_mut.empty:
        lme_mut.loc[lme_mut.index > cut_ts] = lme_mut.loc[lme_mut.index > cut_ts] * 1.65
    cot_mut = cot_clean.copy()
    if not cot_mut.empty:
        cot_mut.loc[cot_mut.index > cut_ts] = cot_mut.loc[cot_mut.index > cut_ts] * 1.65

    mut_db = DEFAULT_TMP_DIR / "_tmp_mut_17y.db"
    shutil.copy2(db_path, mut_db)
    conn = sqlite3.connect(mut_db)
    conn.execute(
        "UPDATE price_bars SET close = close * 1.5, open = open * 1.5, "
        "high = high * 1.5, low = low * 1.5, adj_close = adj_close * 1.5 "
        "WHERE date > '2025-04-03T23:59:59'"
    )
    conn.commit()
    conn.close()

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["TFT_DATA_AS_OF"] = "2025-04-03T23:59:59Z"
    with SessionLocal() as s:
        df_clean, unk_c, _, _, _ = build_tft_dataframe(
            s,
            cfg_base,
            apply_mrmr=False,
            use_snapshot=False,
            drop_missing_target=True,
            allow_public_physical_feeds=True,
            lme_override=lme_clean,
            cot_override=cot_clean,
        )

    mut_engine = create_engine(f"sqlite:///{mut_db.as_posix()}")
    MutSession = sessionmaker(bind=mut_engine)
    with MutSession() as sm:
        df_mut, _, _, _, _ = build_tft_dataframe(
            sm,
            cfg_base,
            apply_mrmr=False,
            use_snapshot=False,
            drop_missing_target=True,
            allow_public_physical_feeds=True,
            lme_override=lme_mut,
            cot_override=cot_mut,
        )
    num_cols = [c for c in (list(unk_c) + list(PHYSICAL_5D_FEATURE_NAMES)) if c in df_clean.columns and c in df_mut.columns]
    max_feat_diff = float(np.max(np.abs(df_clean[num_cols].to_numpy() - df_mut[num_cols].to_numpy())))
    mut_engine.dispose()
    mut_db.unlink(missing_ok=True)

    pos_cut = len(df_clean) - 1
    tail_a = df_clean.tail(25).copy()
    tail_a.index = pd.bdate_range(df_clean.index[-1] + pd.Timedelta(days=1), periods=len(tail_a))
    tail_b = tail_a.copy()
    for col in tail_b.select_dtypes(include=[np.number]).columns:
        if col != "time_idx":
            tail_b[col] = tail_b[col] * 1.50 - 0.10
    df_ext_a = pd.concat([df_clean, tail_a], axis=0)
    df_ext_b = pd.concat([df_clean, tail_b], axis=0)

    har_a, _, _, anc_a = build_v2_vol_stress_features(df_ext_a)
    har_b, _, _, anc_b = build_v2_vol_stress_features(df_ext_b)
    har_gjr_diff = float(
        max(
            float(np.max(np.abs(har_a[pos_cut] - har_b[pos_cut]))),
            float(abs(anc_a["ewma_094_var5"][pos_cut] - anc_b["ewma_094_var5"][pos_cut])),
        )
    )

    tac_a, _, rv_a = build_tactical_5d_features(df_ext_a)
    tac_b, _, rv_b = build_tactical_5d_features(df_ext_b)
    tactical_diff = float(
        max(
            float(np.max(np.abs(tac_a[pos_cut] - tac_b[pos_cut]))),
            float(abs(rv_a[pos_cut] - rv_b[pos_cut])),
        )
    )
    print(
        f"[CHECK 0: MUTANT ZERO-LEAKAGE @ 2025-04-03] feature_store={max_feat_diff:.2e} | "
        f"har_gjr={har_gjr_diff:.2e} | tactical_5d={tactical_diff:.2e}",
        flush=True,
    )
    assert max_feat_diff == 0.0 and har_gjr_diff == 0.0 and tactical_diff == 0.0
    return {
        "feature_store_diff": max_feat_diff,
        "har_gjr_diff": har_gjr_diff,
        "tactical_5d_diff": tactical_diff,
    }


def _build_base_studentt_cone(q50: np.ndarray, rv20: np.ndarray, horizon: int = 5) -> np.ndarray:
    """Build baseline uncalibrated Student-t(5.5) 7-quantile cone around q50."""
    df = 5.5
    t_scale = math.sqrt((df - 2.0) / df)
    z_t = stats.t.ppf(np.asarray(QUANTILES, dtype=np.float64), df=df) * t_scale
    z_t = z_t - z_t[3]
    vol5 = np.maximum(np.asarray(rv20, dtype=np.float64), 1e-4) * math.sqrt(float(horizon))
    return q50[:, None] + vol5[:, None] * z_t[None, :]


def _fit_cutoff_bundle(full_df: pd.DataFrame, cut_pos: int) -> dict[str, Any]:
    """Fit Old Stack (Wide Ridge + Theta + Symmetric CQR) and Paket A strictly on <= cut_pos."""
    from deep_learning.calibration.conformal import fit_weekly_cqr
    from deep_learning.calibration.hybrid import fit_causal_linear_prior, predict_causal_linear_prior
    from deep_learning.calibration.tactical_5d import fit_tactical_5d_engine, predict_tactical_5d
    from deep_learning.calibration.volatility_stress import fit_har_gjr_volatility_stress, resolve_cqr_vol_scale

    sub_df = full_df.iloc[: cut_pos + 1].copy()
    n = len(sub_df)
    val_size = max(120, min(160, int(n * 0.14)))
    purge_gap = 5
    val_end_pos = n - 5
    val_start_pos = val_end_pos - val_size
    train_end_pos = val_start_pos - purge_gap
    assert train_end_pos >= 150, f"Insufficient train slice ({train_end_pos})"

    val_pos = np.arange(val_start_pos, val_end_pos, dtype=int)
    rv20_sub = pd.to_numeric(sub_df["realized_vol_20d"], errors="coerce").fillna(0.012).to_numpy(dtype=np.float64)
    y_val = pd.to_numeric(sub_df["target_5d_log_return"].iloc[val_pos], errors="coerce").to_numpy(dtype=np.float64)

    har_params = fit_har_gjr_volatility_stress(
        sub_df,
        train_end_pos=train_end_pos,
        val_origin_pos=val_pos,
        horizon=5,
    )
    val_cqr_vol = resolve_cqr_vol_scale(
        sub_df,
        val_pos,
        har_gjr_params=har_params,
        fallback_vol=rv20_sub[val_pos],
    )

    # Old point predictor: Causal Core-6 Ridge + 25% Theta-126d prior
    lin_params = fit_causal_linear_prior(
        sub_df,
        train_end_pos=train_end_pos,
        target_col="target_5d_log_return",
        horizon=5,
    )
    val_lin = predict_causal_linear_prior(sub_df, val_pos, lin_params)
    if val_lin is None:
        val_lin = np.zeros(len(val_pos), dtype=np.float64)
    theta_col = "HG=F_theta_5d_prior"
    val_theta = (
        pd.to_numeric(sub_df[theta_col].iloc[val_pos], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if theta_col in sub_df.columns
        else np.zeros(len(val_pos), dtype=np.float64)
    )
    val_q50_old = 0.75 * val_lin + 0.25 * val_theta
    val_raw_q_old = _build_base_studentt_cone(val_q50_old, rv20_sub[val_pos], horizon=5)

    cqr_sym = fit_weekly_cqr(
        y_val,
        val_raw_q_old,
        quantiles=QUANTILES,
        realized_vol=val_cqr_vol,
        method="mult_cqr_vol_normalized",
    )

    # Paket A: Tactical 5D + Two-Sided Asymmetric CQR (apples-to-apples centered on val_raw_q_old,
    # matching production where tactical_5d supplies skew_tilt without replacing stack q50).
    tac_params = fit_tactical_5d_engine(
        sub_df,
        train_end_pos=train_end_pos,
        val_origin_pos=val_pos,
        val_stack_q50=val_q50_old,
        har_gjr_params=har_params,
        horizon=5,
    )
    val_tac = predict_tactical_5d(
        sub_df,
        tac_params,
        har_gjr_params=har_params,
        positions=val_pos,
        stack_q50=val_q50_old,
    )
    cqr_asym = fit_weekly_cqr(
        y_val,
        val_raw_q_old,
        quantiles=QUANTILES,
        realized_vol=val_cqr_vol,
        skew_tilt=val_tac["skew_tilt"],
        prior_blend_lambda=0.35,
        method="asymmetric_cqr_vol_normalized",
    )

    from deep_learning.calibration.volatility_stress import predict_har_gjr_volatility_stress

    tr_vol_pos = np.arange(0, max(train_end_pos - 5, 1), dtype=int)
    tr_stress = predict_har_gjr_volatility_stress(sub_df, har_params, positions=tr_vol_pos)
    train_hat_vol5_med = float(np.nanmedian(tr_stress["hat_vol_5d"])) if len(tr_stress["hat_vol_5d"]) else 0.03
    if not np.isfinite(train_hat_vol5_med) or train_hat_vol5_med <= 1e-4:
        train_hat_vol5_med = 0.03

    emp_y = pd.to_numeric(sub_df["target_5d_log_return"].iloc[:train_end_pos], errors="coerce").to_numpy(dtype=np.float64)
    emp_y = emp_y[np.isfinite(emp_y)]
    emp_q_vec = np.quantile(emp_y, list(QUANTILES)).astype(np.float64)
    emp_probs = np.array(
        [
            float(tac_params["train_class_counts"]["bear"]),
            float(tac_params["train_class_counts"]["range"]),
            float(tac_params["train_class_counts"]["bull"]),
        ],
        dtype=np.float64,
    )
    emp_probs = emp_probs / max(float(emp_probs.sum()), 1.0)

    return {
        "har_params": har_params,
        "lin_params": lin_params,
        "tac_params": tac_params,
        "cqr_sym": cqr_sym,
        "cqr_asym": cqr_asym,
        "train_hat_vol5_med": train_hat_vol5_med,
        "emp_q_vec": emp_q_vec,
        "emp_probs": emp_probs,
    }


def _score_positions(
    full_df: pd.DataFrame,
    positions: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    from deep_learning.calibration.conformal import apply_weekly_cqr
    from deep_learning.calibration.hybrid import predict_causal_linear_prior
    from deep_learning.calibration.tactical_5d import (
        compute_triple_barrier_and_excursion_targets,
        predict_tactical_5d,
    )
    from deep_learning.calibration.volatility_stress import predict_har_gjr_volatility_stress, resolve_cqr_vol_scale

    pos = np.asarray(positions, dtype=int).reshape(-1)
    rv20_all = pd.to_numeric(full_df["realized_vol_20d"], errors="coerce").fillna(0.012).to_numpy(dtype=np.float64)

    lin_pred = predict_causal_linear_prior(full_df, pos, bundle["lin_params"])
    if lin_pred is None:
        lin_pred = np.zeros(len(pos), dtype=np.float64)
    theta_col = "HG=F_theta_5d_prior"
    theta_pred = (
        pd.to_numeric(full_df[theta_col].iloc[pos], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if theta_col in full_df.columns
        else np.zeros(len(pos), dtype=np.float64)
    )
    q50_old = 0.75 * lin_pred + 0.25 * theta_pred
    raw_q_old = _build_base_studentt_cone(q50_old, rv20_all[pos], horizon=5)

    cqr_vol = resolve_cqr_vol_scale(
        full_df,
        pos,
        har_gjr_params=bundle["har_params"],
        fallback_vol=rv20_all[pos],
    )
    wq_old = apply_weekly_cqr(
        raw_q_old,
        quantiles=QUANTILES,
        cqr_params=bundle["cqr_sym"],
        realized_vol=cqr_vol,
    )

    tac_out = predict_tactical_5d(
        full_df,
        bundle["tac_params"],
        har_gjr_params=bundle["har_params"],
        positions=pos,
        stack_q50=q50_old,
    )
    q50_paketa = tac_out["expected_return_unconditional"]
    wq_asym = apply_weekly_cqr(
        raw_q_old,
        quantiles=QUANTILES,
        cqr_params=bundle["cqr_asym"],
        realized_vol=cqr_vol,
        skew_tilt=tac_out["skew_tilt"],
    )

    stress_full = predict_har_gjr_volatility_stress(full_df, bundle["har_params"], positions=pos)

    # Realized settled outcomes using the same rv20_5d barrier scale as fit_tactical_5d_engine
    sig_tb_all = np.clip(rv20_all * math.sqrt(5.0), 0.008, 0.25)
    targets = compute_triple_barrier_and_excursion_targets(
        full_df,
        sig_tb_all,
        horizon=5,
        barrier_kappa=float(bundle["tac_params"].get("barrier_kappa", 0.85)),
        close_thresh=float(bundle["tac_params"].get("close_thresh", 0.50)),
    )

    return {
        "q50_old": q50_old,
        "wq_old": wq_old,
        "q50_paketa": q50_paketa,
        "wq_asym": wq_asym,
        "tac": tac_out,
        "hat_vol_5d": stress_full["hat_vol_5d"],
        "train_hat_vol5_med": np.full(len(pos), float(bundle.get("train_hat_vol5_med", 0.03)), dtype=np.float64),
        "risk_budget_mult": stress_full["risk_budget_mult"],
        "regime": stress_full["regime"],
        "y_r5": targets["r_5d"][pos],
        "y_mfe": targets["mfe_5d"][pos],
        "y_mae": targets["mae_5d"][pos],
        "y_cls": targets["y_cls"][pos],
    }


def _evaluate_cutoff_row(full_df: pd.DataFrame, cut_pos: int, label: str, category: str) -> dict[str, Any]:
    bundle = _fit_cutoff_bundle(full_df, cut_pos)
    sc = _score_positions(full_df, np.asarray([cut_pos], dtype=int), bundle)
    wq_old = sc["wq_old"][0]
    wq_asym = sc["wq_asym"][0]
    tac = sc["tac"]
    y_r5 = float(sc["y_r5"][0])
    y_mfe = float(sc["y_mfe"][0])
    y_mae = float(sc["y_mae"][0])
    y_cls = int(sc["y_cls"][0])
    stance = str(tac["stance"][0])
    active = bool(tac["signal_active"][0])
    scen = float(tac["primary_scenario_return"][0]) if np.isfinite(tac["primary_scenario_return"][0]) else None
    inval = float(tac["invalidation_return"][0]) if np.isfinite(tac["invalidation_return"][0]) else None
    q50_old = float(wq_old[3])

    old_dir_hit = bool((q50_old >= 0.0 and y_r5 >= 0.0) or (q50_old < 0.0 and y_r5 < 0.0))
    paketa_dir_hit = None
    if active:
        paketa_dir_hit = bool((stance == "BULLISH" and y_r5 >= 0.0) or (stance == "BEARISH" and y_r5 < 0.0))

    return {
        "cutoff": full_df.index[cut_pos].strftime("%Y-%m-%d"),
        "category": category,
        "event": label,
        "actual_r5": round(y_r5, 5),
        "actual_mfe": round(y_mfe, 5),
        "actual_mae": round(-y_mae, 5),
        "actual_cls": ["BEAR", "RANGE", "BULL"][y_cls] if y_cls in (0, 1, 2) else "N/A",
        "old_q50": round(q50_old, 5),
        "old_q10": round(float(wq_old[1]), 5),
        "old_q90": round(float(wq_old[5]), 5),
        "old_q02": round(float(wq_old[0]), 5),
        "old_q98": round(float(wq_old[6]), 5),
        "old_hit80": bool(wq_old[1] <= y_r5 <= wq_old[5]),
        "old_dir_hit": old_dir_hit,
        "p_bull": round(float(tac["p_bull"][0]), 4),
        "p_range": round(float(tac["p_range"][0]), 4),
        "p_bear": round(float(tac["p_bear"][0]), 4),
        "stance": stance,
        "active": active,
        "exp_uncond": round(float(tac["expected_return_unconditional"][0]), 5),
        "scen_target": round(scen, 5) if scen is not None else None,
        "invalidation": round(inval, 5) if inval is not None else None,
        "pred_mfe": round(float(tac["mfe_5d"][0]), 5),
        "pred_mae": round(-float(tac["mae_5d"][0]), 5),
        "skew_tilt": round(float(tac["skew_tilt"][0]), 4),
        "asym_q10": round(float(wq_asym[1]), 5),
        "asym_q90": round(float(wq_asym[5]), 5),
        "asym_hit80": bool(wq_asym[1] <= y_r5 <= wq_asym[5]),
        "paketa_dir_hit": paketa_dir_hit,
        "regime": str(sc["regime"][0]),
    }


def _print_suite_rows(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ({len(rows)} weeks) ===", flush=True)
    header = (
        f"{'Date':10s} | {'Old q50':>8s} {'Old PI80':>15s} | "
        f"{'P(B/R/S)':>12s} {'Stance':11s} {'Target':>8s} {'MFE/MAE':>14s} {'Asym PI80':>15s} | "
        f"{'Real 5D':>8s} {'Real Hi/Lo':>14s} | Old/New"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in rows:
        old_band = f"[{r['old_q10']*100:+4.1f},{r['old_q90']*100:+4.1f}]"
        asym_band = f"[{r['asym_q10']*100:+4.1f},{r['asym_q90']*100:+4.1f}]"
        probs = f"{int(round(r['p_bull']*100)):2d}/{int(round(r['p_range']*100)):2d}/{int(round(r['p_bear']*100)):2d}"
        tgt = f"{r['scen_target']*100:+6.2f}%" if r["scen_target"] is not None else "  RANGE"
        mfe_mae = f"{r['pred_mfe']*100:+4.1f}/{r['pred_mae']*100:+4.1f}%"
        real_hl = f"{r['actual_mfe']*100:+4.1f}/{r['actual_mae']*100:+4.1f}%"
        nhit = "N/A" if r["paketa_dir_hit"] is None else ("HIT" if r["paketa_dir_hit"] else "MIS")
        ohit = "HIT" if r["old_dir_hit"] else "MIS"
        print(
            f"{r['cutoff']:10s} | {r['old_q50']*100:+7.2f}% {old_band:>15s} | "
            f"{probs:>12s} {r['stance']:11s} {tgt:>8s} {mfe_mae:>14s} {asym_band:>15s} | "
            f"{r['actual_r5']*100:+7.2f}% {real_hl:>14s} | {ohit}/{nhit}",
            flush=True,
        )


def _portfolio_stats(noov_actual: np.ndarray, weights: np.ndarray, bps_cost: float) -> dict[str, float]:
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
    wins = float(np.sum(net[net > 0.0]))
    losses = float(np.abs(np.sum(net[net < 0.0])))
    pf = float(wins / losses) if losses > 1e-8 else 2.0
    return {
        "sharpe": round(sr, 4),
        "sortino": round(sortino, 4),
        "cagr": round(cagr, 4),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 4),
        "profit_factor": round(pf, 4),
    }


def _ece_multiclass(probs: np.ndarray, y_cls: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_cls).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _magnitude_hits_5d(y_log: np.ndarray, pred_log: np.ndarray) -> dict[str, float]:
    y_pct = (np.exp(np.clip(y_log, -0.8, 0.8)) - 1.0) * 100.0
    p_pct = (np.exp(np.clip(pred_log, -0.8, 0.8)) - 1.0) * 100.0
    abs_y = np.abs(y_pct)
    abs_p = np.abs(p_pct)
    same = np.sign(y_pct) == np.sign(p_pct)
    mm = abs_y >= 1.5
    big = abs_y >= 3.5
    rh40 = float(np.mean(same[mm] & (abs_p[mm] >= 0.40 * abs_y[mm]) & (abs_p[mm] <= 2.00 * abs_y[mm]))) if np.any(mm) else 0.0
    tiny = float(np.mean(same[big] & (abs_p[big] < 0.25 * abs_y[big]))) if np.any(big) else 0.0
    return {
        "real_hit_40": round(rh40, 4),
        "tiny_false_hit_rate": round(tiny, 4),
        "med_abs_pct": round(float(np.median(abs_p)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Leakage Benchmark: Old q50/Sym-CQR vs Paket A")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--output", default=str(DEFAULT_TMP_DIR / "paket_a_benchmark.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-random-weeks", type=int, default=10)
    parser.add_argument("--refresh-db", action="store_true")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _seed_17y_db(db_path, refresh=args.refresh_db)

    from app.db import SessionLocal
    from app.eval_metrics import crps_skill, winkler_interval_score
    from deep_learning.config import get_tft_config
    from deep_learning.data.feature_store import build_tft_dataframe
    from deep_learning.training.metrics import directional_accuracy

    cfg_base = replace(
        get_tft_config(),
        training=replace(get_tft_config().training, lookback_days=6500),
    )

    leakage_check = _run_mutant_leakage_checks(cfg_base, db_path)

    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["TFT_DATA_AS_OF"] = "2026-11-28T23:59:59Z"
    with SessionLocal() as s:
        full_df, _, _, _, _ = build_tft_dataframe(
            s,
            cfg_base,
            apply_mrmr=False,
            use_snapshot=False,
            drop_missing_target=True,
            allow_public_physical_feeds=True,
        )

    target_close = pd.to_numeric(full_df["target_close"], errors="coerce").to_numpy(dtype=np.float64)
    true_5d = np.full(len(full_df), np.nan, dtype=np.float64)
    true_5d[:-5] = np.log(target_close[5:] / target_close[:-5])
    valid_idx = np.where(np.isfinite(true_5d))[0]

    # Suite A: Random 10 non-overlapping weeks (2016..2026)
    rng = np.random.default_rng(int(args.seed))
    pool = [
        int(i)
        for i in valid_idx
        if i >= 1200 and full_df.index[i] >= pd.Timestamp("2016-01-01")
    ]
    nonov_pool = pool[::5]
    chosen = sorted(int(x) for x in rng.choice(nonov_pool, size=min(int(args.n_random_weeks), len(nonov_pool)), replace=False))
    random10_rows = [
        _evaluate_cutoff_row(full_df, idx_pos, f"Random Week #{k+1}", "Random")
        for k, idx_pos in enumerate(chosen)
    ]
    _print_suite_rows("SUITE A: RANDOM 10 NON-OVERLAPPING WEEKS (ZERO-LEAKAGE)", random10_rows)

    # Suite B: 18 Historical Regime Cutoffs
    event18_rows: list[dict[str, Any]] = []
    for req_date, cat, desc in EVENT_CUTOFFS:
        cand = np.where((full_df.index <= pd.Timestamp(req_date)) & np.isfinite(true_5d))[0]
        if len(cand) == 0:
            continue
        cpos = int(cand[-1])
        if cpos < 600:
            continue
        event18_rows.append(_evaluate_cutoff_row(full_df, cpos, desc, cat))
    _print_suite_rows("SUITE B: 18 HISTORICAL REGIME CUTOFFS (ZERO-LEAKAGE)", event18_rows)

    # Suite C: 8-Fold Expanding Walk-Forward (2,000 OOS days / 400 non-overlapping weeks)
    oos_2000_pos = valid_idx[-2000:]
    assert len(oos_2000_pos) == 2000

    fold_arrays: list[dict[str, np.ndarray]] = []
    fold_diagnostics: list[dict[str, Any]] = []
    for k in range(8):
        f_pos = oos_2000_pos[k * 250 : (k + 1) * 250]
        cut_pos = int(f_pos[0]) - 1
        bundle = _fit_cutoff_bundle(full_df, cut_pos)
        sc = _score_positions(full_df, f_pos, bundle)
        emp_q = np.repeat(bundle["emp_q_vec"].reshape(1, -1), len(f_pos), axis=0)
        emp_p = np.repeat(bundle["emp_probs"].reshape(1, -1), len(f_pos), axis=0)
        fold_arrays.append({**sc, "emp_q": emp_q, "emp_probs": emp_p})
        f_act = sc["tac"]["signal_active"]
        f_da = float(directional_accuracy(sc["y_r5"][f_act], sc["tac"]["primary_scenario_return"][f_act])) if f_act.any() else None
        fold_diagnostics.append(
            {
                "fold": int(k),
                "physical_pillar_enabled": bool(bundle["tac_params"].get("physical_pillar_enabled", False)),
                "active_coverage": round(float(np.mean(f_act)), 4),
                "active_da": round(f_da, 4) if f_da is not None else None,
                "active_n": int(np.sum(f_act)),
            }
        )

    y_r5 = np.concatenate([fa["y_r5"] for fa in fold_arrays])
    y_mfe = np.concatenate([fa["y_mfe"] for fa in fold_arrays])
    y_mae = np.concatenate([fa["y_mae"] for fa in fold_arrays])
    y_cls = np.concatenate([fa["y_cls"] for fa in fold_arrays])
    q50_old = np.concatenate([fa["q50_old"] for fa in fold_arrays])
    wq_old = np.vstack([fa["wq_old"] for fa in fold_arrays])
    q50_paketa = np.concatenate([fa["q50_paketa"] for fa in fold_arrays])
    wq_asym = np.vstack([fa["wq_asym"] for fa in fold_arrays])
    emp_q = np.vstack([fa["emp_q"] for fa in fold_arrays])
    emp_probs = np.vstack([fa["emp_probs"] for fa in fold_arrays])
    hat_vol5 = np.concatenate([fa["hat_vol_5d"] for fa in fold_arrays])
    train_hv5_med = np.concatenate([fa["train_hat_vol5_med"] for fa in fold_arrays])
    rb_mult = np.concatenate([fa["risk_budget_mult"] for fa in fold_arrays])

    p_bear = np.concatenate([fa["tac"]["p_bear"] for fa in fold_arrays])
    p_range = np.concatenate([fa["tac"]["p_range"] for fa in fold_arrays])
    p_bull = np.concatenate([fa["tac"]["p_bull"] for fa in fold_arrays])
    probs = np.column_stack([p_bear, p_range, p_bull])
    pred_mfe = np.concatenate([fa["tac"]["mfe_5d"] for fa in fold_arrays])
    pred_mae = np.concatenate([fa["tac"]["mae_5d"] for fa in fold_arrays])
    active_mask = np.concatenate([fa["tac"]["signal_active"] for fa in fold_arrays])
    scen_ret = np.concatenate([fa["tac"]["primary_scenario_return"] for fa in fold_arrays])
    inval_ret = np.concatenate([fa["tac"]["invalidation_return"] for fa in fold_arrays])
    stance_all = np.concatenate([fa["tac"]["stance"] for fa in fold_arrays])

    # Active intra-week target hit vs invalidation hit diagnostics
    if active_mask.any():
        bull_act = stance_all == "BULLISH"
        bear_act = stance_all == "BEARISH"
        tgt_hit = np.where(
            bull_act,
            y_mfe >= np.abs(scen_ret),
            np.where(bear_act, y_mae >= np.abs(scen_ret), False),
        )
        inv_hit = np.where(
            bull_act,
            y_mae >= np.abs(inval_ret),
            np.where(bear_act, y_mfe >= np.abs(inval_ret), False),
        )
        active_target_hit_rate = float(np.mean(tgt_hit[active_mask]))
        active_invalidation_hit_rate = float(np.mean(inv_hit[active_mask]))
    else:
        active_target_hit_rate = 0.0
        active_invalidation_hit_rate = 0.0

    # 3-Class Calibration
    idx_n = np.arange(len(y_cls))
    ll_model = float(-np.mean(np.log(np.clip(probs[idx_n, y_cls], 1e-9, 1.0))))
    ll_clim = float(-np.mean(np.log(np.clip(emp_probs[idx_n, y_cls], 1e-9, 1.0))))
    onehot = np.eye(3, dtype=np.float64)[y_cls]
    brier_model = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    brier_clim = float(np.mean(np.sum((emp_probs - onehot) ** 2, axis=1)))
    ece_model = _ece_multiclass(probs, y_cls)

    # Direction & Conditional Target Quality
    old_da_all = float(directional_accuracy(y_r5, q50_old))
    paketa_uncond_da = float(directional_accuracy(y_r5, q50_paketa))
    active_cov = float(np.mean(active_mask))
    active_da = float(directional_accuracy(y_r5[active_mask], scen_ret[active_mask])) if active_mask.any() else 0.5
    old_mag = _magnitude_hits_5d(y_r5, q50_old)
    paketa_active_mag = (
        _magnitude_hits_5d(y_r5[active_mask], scen_ret[active_mask])
        if active_mask.any()
        else {"real_hit_40": 0.0, "tiny_false_hit_rate": 0.0, "med_abs_pct": 0.0}
    )

    # Path Excursions MFE / MAE
    def _oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        den = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return float(1.0 - np.sum((y_true - y_pred) ** 2) / max(den, 1e-12))

    mfe_r2 = _oos_r2(y_mfe, pred_mfe)
    mae_r2 = _oos_r2(y_mae, pred_mae)
    mfe_sp = float(stats.spearmanr(y_mfe, pred_mfe).statistic)
    mae_sp = float(stats.spearmanr(y_mae, pred_mae).statistic)
    asym_dir_hit = float(np.mean(np.sign(np.log(np.maximum(pred_mfe, 1e-4) / np.maximum(pred_mae, 1e-4))) == np.sign(y_r5)))

    # Cone Quality: Symmetric vs Two-Sided Asymmetric CQR
    def _cone_stats(wq: np.ndarray) -> dict[str, float]:
        q02, q10, q90, q98 = wq[:, 0], wq[:, 1], wq[:, 5], wq[:, 6]
        miss_lo = float(np.mean(y_r5 < q10))
        miss_hi = float(np.mean(y_r5 > q90))
        pi80 = float(np.mean((y_r5 >= q10) & (y_r5 <= q90)))
        pi96 = float(np.mean((y_r5 >= q02) & (y_r5 <= q98)))
        w80 = float(winkler_interval_score(y_r5, q10, q90, alpha=0.20))
        cs = float(crps_skill(y_r5, wq, emp_q, QUANTILES))
        qcross = float(np.mean(np.any(np.diff(wq, axis=1) < -1e-7, axis=1)))
        return {
            "pi80": round(pi80, 4),
            "pi96": round(pi96, 4),
            "winkler_80": round(w80, 5),
            "miss_lo_10": round(miss_lo, 4),
            "miss_hi_10": round(miss_hi, 4),
            "tail_imbalance": round(abs(miss_lo - miss_hi), 4),
            "crps_skill": round(cs, 4),
            "qcross": round(qcross, 6),
        }

    cone_old = _cone_stats(wq_old)
    cone_asym = _cone_stats(wq_asym)

    # Portfolio Utility (400 non-overlapping weeks) — strictly causal fold-train vol median
    y_noov = y_r5[::5]
    hv_noov = hat_vol5[::5]
    med_v_causal = train_hv5_med[::5]
    rb_noov = rb_mult[::5]
    vol_scale = np.clip(med_v_causal / np.maximum(hv_noov, 1e-4), 0.35, 1.80) * rb_noov
    w_old = np.sign(q50_old[::5]) * vol_scale
    act_noov = active_mask[::5]
    scen_noov = np.where(act_noov, np.sign(scen_ret[::5]), 0.0)
    w_paketa_active = scen_noov * vol_scale
    w_paketa_prob = np.clip((p_bull[::5] - p_bear[::5]) * 2.5, -1.0, 1.0) * vol_scale

    summary = {
        "proxy_note": "q50_old and both CQR cones are centered on the Linear+Theta proxy (matching production separation where tactical_5d supplies skew_tilt to TFT+Chronos-2 without replacing q50).",
        "leakage_check": leakage_check,
        "random10": {
            "rows": random10_rows,
            "old_dir_hits": sum(1 for r in random10_rows if r["old_dir_hit"]),
            "old_pi80_hits": sum(1 for r in random10_rows if r["old_hit80"]),
            "paketa_active_calls": sum(1 for r in random10_rows if r["active"]),
            "paketa_active_hits": sum(1 for r in random10_rows if r["paketa_dir_hit"] is True),
            "asym_pi80_hits": sum(1 for r in random10_rows if r["asym_hit80"]),
        },
        "event18": {
            "rows": event18_rows,
            "old_dir_hits": sum(1 for r in event18_rows if r["old_dir_hit"]),
            "old_pi80_hits": sum(1 for r in event18_rows if r["old_hit80"]),
            "paketa_active_calls": sum(1 for r in event18_rows if r["active"]),
            "paketa_active_hits": sum(1 for r in event18_rows if r["paketa_dir_hit"] is True),
            "asym_pi80_hits": sum(1 for r in event18_rows if r["asym_hit80"]),
        },
        "walkforward_8fold_2000d": {
            "folds": fold_diagnostics,
            "classification_3class": {
                "logloss_model": round(ll_model, 5),
                "logloss_climatology": round(ll_clim, 5),
                "brier_model": round(brier_model, 5),
                "brier_climatology": round(brier_clim, 5),
                "ece": round(ece_model, 5),
            },
            "direction_and_amplitude": {
                "old_proxy_all_da": round(old_da_all, 4),
                "old_all_da": round(old_da_all, 4),
                "paketa_uncond_da": round(paketa_uncond_da, 4),
                "paketa_active_coverage": round(active_cov, 4),
                "paketa_active_da": round(active_da, 4),
                "paketa_active_target_hit_rate": round(active_target_hit_rate, 4),
                "paketa_active_invalidation_hit_rate": round(active_invalidation_hit_rate, 4),
                "old_magnitude": old_mag,
                "paketa_active_magnitude": paketa_active_mag,
            },
            "path_excursions": {
                "mfe_oos_r2": round(mfe_r2, 4),
                "mae_oos_r2": round(mae_r2, 4),
                "mfe_spearman": round(mfe_sp, 4),
                "mae_spearman": round(mae_sp, 4),
                "excursion_asymmetry_dir_hit": round(asym_dir_hit, 4),
            },
            "risk_cone": {
                "old_symmetric_cqr": cone_old,
                "paketa_asymmetric_cqr": cone_asym,
            },
            "portfolio_400_noov": {
                "old_vol_budget_4bp": _portfolio_stats(y_noov, w_old, 4.0),
                "old_vol_budget_8bp": _portfolio_stats(y_noov, w_old, 8.0),
                "paketa_active_4bp": _portfolio_stats(y_noov, w_paketa_active, 4.0),
                "paketa_active_8bp": _portfolio_stats(y_noov, w_paketa_active, 8.0),
                "paketa_prob_4bp": _portfolio_stats(y_noov, w_paketa_prob, 4.0),
                "paketa_prob_8bp": _portfolio_stats(y_noov, w_paketa_prob, 8.0),
            },
        },
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUITE C: 8-FOLD WALK-FORWARD SUMMARY (2,000 OOS DAYS / 400 WEEKS) ===", flush=True)
    print(json.dumps(summary["walkforward_8fold_2000d"], indent=2), flush=True)
    print("\n=== RANDOM-10 & EVENT-18 HIT COUNTS ===", flush=True)
    print(
        json.dumps(
            {
                "random10": {k: v for k, v in summary["random10"].items() if k != "rows"},
                "event18": {k: v for k, v in summary["event18"].items() if k != "rows"},
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"Saved full benchmark JSON -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
