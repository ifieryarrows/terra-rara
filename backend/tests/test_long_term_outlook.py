"""Offline unit and integration tests for the Long-Term Copper Outlook Engine (20D / 60D)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import long_term_routes
from app.long_term_models import LongTermOutlookSnapshot
from app.models import PriceBar
from long_term.backtest import (
    brier_multiclass,
    purged_walk_forward_splits,
    quantile_crossing_rate,
    run_purged_walk_forward_suite,
    sharpe_hac,
)
from long_term.features import (
    LONG_TERM_SYMBOLS,
    build_long_term_feature_panel,
    clean_price_rows_to_series,
)
from long_term.model import fit_and_predict_long_term_outlook
from long_term.schemas import LongTermOutlookResponse
from long_term.service import run_long_term_outlook_stage


def _make_synthetic_daily_panel(
    n_bdays: int = 1350,
    *,
    seed: int = 42,
    start: str = "2021-01-04",
) -> pd.DataFrame:
    """Create a correlated synthetic weekday price panel for all long-term symbols."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_bdays)
    dxy_ret = rng.normal(0.0001, 0.0045, size=n_bdays)
    china_ret = rng.normal(0.0001, 0.011, size=n_bdays)
    # Copper negatively correlated with USD and positively with China/industrial risk
    hg_ret = -0.35 * dxy_ret + 0.30 * china_ret + rng.normal(0.0002, 0.012, size=n_bdays)

    panel: dict[str, np.ndarray] = {}
    base_prices = {
        "HG=F": 4.2,
        "DX-Y.NYB": 100.0,
        "CL=F": 72.0,
        "GXC": 78.0,
        "COPX": 38.0,
        "FCX": 42.0,
        "SCCO": 75.0,
        "RIO": 66.0,
        "BHP": 58.0,
        "FXA": 66.0,
        "XME": 54.0,
        "USDCNH=X": 7.1,
        "CNY=X": 7.1,
        "GC=F": 2400.0,
        "^VIX": 18.0,
        "EWY": 64.0,
        "SMH": 180.0,
        "SI=F": 28.0,
        "AUDUSD=X": 0.67,
        "CLP=X": 910.0,
        "HYG": 78.0,
    }
    for sym in LONG_TERM_SYMBOLS:
        if sym == "HG=F":
            r = hg_ret
        elif sym == "DX-Y.NYB":
            r = dxy_ret
        elif sym in ("USDCNH=X", "CNY=X", "CLP=X"):
            r = -0.35 * china_ret + 0.30 * dxy_ret + rng.normal(0.0, 0.003, size=n_bdays)
        elif sym == "^VIX":
            r = -1.5 * china_ret + rng.normal(0.0, 0.04, size=n_bdays)
        elif sym in ("GC=F", "SI=F"):
            r = -0.25 * dxy_ret + rng.normal(0.0001, 0.008, size=n_bdays)
        elif sym in ("GXC", "FXA", "AUDUSD=X", "EWY", "SMH", "HYG"):
            r = china_ret + rng.normal(0.0, 0.005, size=n_bdays)
        elif sym == "CL=F":
            r = 0.25 * china_ret + rng.normal(0.0001, 0.016, size=n_bdays)
        else:
            r = 1.2 * hg_ret + rng.normal(0.0001, 0.011, size=n_bdays)
        panel[sym] = base_prices[sym] * np.exp(np.cumsum(r))
    if "^VIX" in panel:
        panel["^VIX"] = np.clip(panel["^VIX"], 10.0, 75.0)
    return pd.DataFrame(panel, index=dates)


def _make_synthetic_fred(dates: pd.DatetimeIndex, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(dates)
    dgs10 = 3.5 + np.cumsum(rng.normal(0.0, 0.03, size=n))
    t10yie = 2.2 + np.cumsum(rng.normal(0.0, 0.015, size=n))
    dtwex = 115.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n)))
    nfci = np.cumsum(rng.normal(0.0, 0.03, size=n))
    walcl = 7.5e6 * np.exp(np.cumsum(rng.normal(0.0002, 0.002, size=n)))
    cn_cli = 100.0 + np.cumsum(rng.normal(0.0, 0.08, size=n))
    us_cli = 100.0 + np.cumsum(rng.normal(0.0, 0.06, size=n))
    return {
        "DGS10": pd.DataFrame({"date": dates, "value": np.clip(dgs10, 0.5, 8.0)}),
        "T10YIE": pd.DataFrame({"date": dates, "value": np.clip(t10yie, 0.5, 5.0)}),
        "DTWEXBGS": pd.DataFrame({"date": dates, "value": dtwex}),
        "NFCI": pd.DataFrame({"date": dates, "value": nfci}),
        "WALCL": pd.DataFrame({"date": dates, "value": walcl}),
        "CHNLOLITONOSTSAM": pd.DataFrame({"date": dates, "value": cn_cli}),
        "USALOLITONOSTSAM": pd.DataFrame({"date": dates, "value": us_cli}),
    }


def test_clean_price_rows_dedup_adj_close_and_weekend_exclusion():
    rows = [
        # Legacy 04:00 UTC row should lose to canonical 00:00 UTC row on the same calendar date
        ("2026-11-16T04:00:00+00:00", 9.9, 10.2, 9.8, 10.0, 5000.0, None),
        ("2026-11-16T00:00:00+00:00", 9.9, 10.2, 9.8, 10.0, 5000.0, 9.5),
        # Weekend Sunday ghost bar should be dropped
        ("2026-11-15T00:00:00+00:00", 9.8, 9.9, 9.7, 9.85, 100.0, 9.4),
        # Valid row missing adj_close should fall back to close
        ("2026-11-17T00:00:00+00:00", 10.0, 10.3, 9.9, 10.25, 4200.0, None),
        # Non-positive / non-finite closes should be dropped
        ("2026-11-18T00:00:00+00:00", 10.0, 10.1, 9.9, -1.0, 100.0, 9.0),
        ("2026-11-19T00:00:00+00:00", 10.0, 10.1, 9.9, float("nan"), 100.0, 9.0),
        # Synthetic test fixture row leaked alongside real prices should be dropped
        ("2026-11-20T00:00:00+00:00", 100.0, 105.0, 95.0, 102.0, 1000.0, 102.0),
    ]
    ser = clean_price_rows_to_series(rows, "RIO")
    assert list(ser.index.strftime("%Y-%m-%d")) == ["2026-11-16", "2026-11-17"]
    assert ser.loc["2026-11-16"] == pytest.approx(9.5)
    assert ser.loc["2026-11-17"] == pytest.approx(10.25)


def test_weekly_causal_feature_alignment_and_zero_future_leakage():
    daily = _make_synthetic_daily_panel(n_bdays=900, seed=11)
    fred = _make_synthetic_fred(daily.index, seed=11)

    bundle_orig = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=fred)
    cutoff_pos = 120
    cutoff_friday = bundle_orig.panel.index[cutoff_pos]

    # Mutate all daily prices and FRED observations strictly after cutoff_friday
    mutated_daily = daily.copy()
    mutated_daily.loc[mutated_daily.index > cutoff_friday, :] *= 4.5

    mutated_fred = {}
    for k, df in fred.items():
        copy_df = df.copy()
        # Verify strict publication lag causal boundaries (7d for DTWEXBGS/NFCI/WALCL, 45d for OECD CLI)
        if k in ("DTWEXBGS", "NFCI", "WALCL"):
            copy_df.loc[copy_df["date"] >= cutoff_friday - pd.Timedelta(days=3), "value"] *= 3.0
        elif k in ("CHNLOLITONOSTSAM", "USALOLITONOSTSAM"):
            copy_df.loc[copy_df["date"] >= cutoff_friday - pd.Timedelta(days=35), "value"] += 25.0
        else:
            copy_df.loc[copy_df["date"] > cutoff_friday, "value"] += 15.0
        mutated_fred[k] = copy_df

    bundle_mut = build_long_term_feature_panel(
        mutated_daily, target_symbol="HG=F", fred_frames=mutated_fred
    )

    fcols = bundle_orig.feature_columns + ["sigma_w"]
    orig_slice = bundle_orig.panel.iloc[: cutoff_pos + 1][fcols]
    mut_slice = bundle_mut.panel.iloc[: cutoff_pos + 1][fcols]

    pd.testing.assert_frame_equal(orig_slice, mut_slice, check_exact=False, rtol=1e-12, atol=1e-12)


def test_purged_walk_forward_splits_enforce_horizon_purge_gap():
    valid = np.arange(52, 420)
    for horizon_weeks in (4, 12):
        splits = purged_walk_forward_splits(valid, horizon_weeks, n_folds=5, min_train=120)
        assert len(splits) == 5
        for tr, te in splits:
            assert int(tr.max()) + horizon_weeks <= int(te.min())
            assert np.intersect1d(tr, te).size == 0


def test_ensemble_outputs_non_crossing_quantiles_and_calibrated_probs():
    daily = _make_synthetic_daily_panel(n_bdays=1400, seed=21)
    fred = _make_synthetic_fred(daily.index, seed=21)

    from long_term.model import LongTermModelParams

    for use_fred in (True, False):
        bundle = build_long_term_feature_panel(
            daily,
            target_symbol="HG=F",
            fred_frames=fred if use_fred else None,
        )
        test_params = (
            LongTermModelParams()
            if use_fred
            else LongTermModelParams(tree_iterations=100, mlp_epochs=15, mlp_seeds=(42,))
        )
        validation = run_purged_walk_forward_suite(bundle.panel, n_folds=5, params=test_params)
        resp = fit_and_predict_long_term_outlook(
            bundle, validation=validation, symbol="HG=F", params=test_params
        )

        assert resp.status == "ok"
        assert resp.fred_macro_enabled if hasattr(resp, "fred_macro_enabled") else True
        assert resp.data_window is not None
        assert resp.data_window.fred_macro_enabled is use_fred
        assert set(resp.horizons.keys()) == {"20D", "60D", "120D"}
        assert resp.default_horizon == "60D"
        assert resp.model_version == "lt_committee_v5"

        for h_key, exp_weeks, exp_ann in (("20D", 4, 12.0), ("60D", 12, 4.0), ("120D", 26, 2.0)):
            fc = resp.horizons[h_key]
            assert fc.horizon_weeks == exp_weeks
            assert (
                fc.price_q10
                <= fc.price_q25
                <= fc.target_price_q50
                <= fc.price_q75
                <= fc.price_q90
            )
            assert (
                fc.return_q10
                <= fc.return_q25
                <= fc.expected_return
                <= fc.return_q75
                <= fc.return_q90
            )
            assert fc.expected_return_pct == pytest.approx(fc.expected_return * 100.0, abs=1e-2)
            assert 0.0 <= fc.prob_bullish <= 1.0
            assert 0.0 <= fc.prob_neutral <= 1.0
            assert 0.0 <= fc.prob_bearish <= 1.0
            assert (fc.prob_bullish + fc.prob_neutral + fc.prob_bearish) == pytest.approx(
                1.0, abs=1e-3
            )
            assert 0.0 <= fc.conviction <= 1.0
            assert fc.stance in {"BULLISH", "NEUTRAL", "BEARISH"}
            assert fc.institutional_rating in {
                "STRONG_OVERWEIGHT",
                "OVERWEIGHT",
                "NEUTRAL",
                "UNDERWEIGHT",
                "STRONG_UNDERWEIGHT",
            }
            assert fc.asymmetry_ratio is not None and fc.asymmetry_ratio > 0.0
            assert fc.core_asymmetry_ratio is not None and fc.core_asymmetry_ratio > 0.0
            assert fc.display_mode in {"target_price", "regime_valuation"}
            if h_key == "120D":
                assert fc.display_mode == "regime_valuation"
            assert fc.valuation_regime in {"UNDERVALUED", "FAIR_VALUE", "OVERVALUED"}
            assert fc.invalidation_trigger and len(fc.invalidation_trigger) > 10
            assert fc.signal_active is (fc.stance != "NEUTRAL")
            if fc.signal_active:
                assert fc.scenario_mid_price is not None
                assert fc.scenario_target_price is not None
                assert fc.invalidation_price is not None
            assert fc.components.tabm_quantile_return is not None
            assert fc.components.mlp_plr_return is not None
            assert fc.components.catboost_return is None
            assert fc.components.lgbm_quantile_return is not None
            assert fc.components.xgboost_return is not None
            if h_key == "20D":
                assert fc.components.theta_weight == pytest.approx(0.0, abs=1e-6)
                assert fc.components.macro_ridge_weight == pytest.approx(0.30, abs=1e-4)
            assert fc.components.sign_magnitude_return is None
            assert fc.components.sign_magnitude_weight == pytest.approx(0.0, abs=1e-6)
            assert fc.components.tree_weight is not None and fc.components.tree_weight <= 0.65 + 1e-4
            assert fc.components.mlp_weight is not None and fc.components.mlp_weight >= 0.25 - 1e-4
            assert fc.components.theta_weight <= 0.20 + 1e-4
            assert fc.components.consensus_agreement is not None and 0.0 <= fc.components.consensus_agreement <= 1.0
            assert fc.components.dispersion_scale is not None and fc.components.dispersion_scale >= 1.0
            assert (
                fc.components.tree_weight
                + fc.components.mlp_weight
                + (fc.components.sign_magnitude_weight or 0.0)
                + fc.components.macro_ridge_weight
                + fc.components.theta_weight
            ) == pytest.approx(1.0, abs=1e-3)
            assert fc.components.shrinkage_alpha == pytest.approx(1.0, abs=1e-6)
            assert len(fc.key_drivers) > 0

            val = resp.validation[h_key]
            assert val.purge_gap_weeks == exp_weeks
            assert val.annualisation == exp_ann
            assert val.quantile_crossing_rate == 0.0
            assert val.n_folds >= 4
            assert val.n_non_overlapping_samples > 0
            assert val.ccc is not None and -1.0 <= val.ccc <= 1.0
            assert val.high_conviction_da is not None and 0.0 <= val.high_conviction_da <= 1.0
            assert val.consensus_active_da is not None and 0.0 <= val.consensus_active_da <= 1.0
            assert val.consensus_active_coverage is not None and 0.0 <= val.consensus_active_coverage <= 1.0
            assert val.real_hit_40 is not None and 0.0 <= val.real_hit_40 <= 1.0
            assert val.scenario_rh40 is not None and 0.0 <= val.scenario_rh40 <= 1.0
            assert val.scenario_profit_factor is not None and val.scenario_profit_factor >= 0.0
            assert 0.0 <= val.pi80_coverage <= 1.0
            assert val.brier_score >= 0.0
            assert val.sized_sharpe_ratio is not None and np.isfinite(val.sized_sharpe_ratio)
            assert val.magnitude_ratio is not None and val.magnitude_ratio >= 0.0
            assert val.pearson_r is not None and -1.0 <= val.pearson_r <= 1.0
            assert val.madl_skill is not None and np.isfinite(val.madl_skill)
            assert val.direction_magnitude_score is not None and 0.0 <= val.direction_magnitude_score <= 1.0
            assert val.crps_skill is not None and np.isfinite(val.crps_skill)
            assert val.winkler_skill is not None and np.isfinite(val.winkler_skill)
            assert val.cc_p_value is not None and 0.0 <= val.cc_p_value <= 1.0
            assert val.quality_gate_passed in {True, False}
            assert val.quality_gate_score is not None and 0.0 <= val.quality_gate_score <= 100.0

        assert resp.macro_scorecard is not None
        assert set(resp.macro_scorecard.pillars.keys()) == {
            "trend_structure",
            "usd_macro",
            "china_industrial_demand",
            "cross_asset_confirmation",
        }
        for pillar in resp.macro_scorecard.pillars.values():
            assert -1.0 <= pillar.score <= 1.0
            assert 0 <= pillar.score_pct <= 100
            assert len(pillar.metrics) > 0


def test_worker_stage_db_snapshot_roundtrip_offline_and_fail_open(monkeypatch):
    import requests
    import yfinance as yf

    def _no_network(*_args, **_kwargs):
        raise AssertionError("Offline test must never invoke network calls")

    monkeypatch.setattr(yf, "download", _no_network)
    monkeypatch.setattr(requests, "get", _no_network)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    PriceBar.__table__.create(bind=engine)
    LongTermOutlookSnapshot.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)

    try:
        # Empty DB fails open cleanly without raising
        with Session() as session:
            fail_res = run_long_term_outlook_stage(
                session, symbol="HG=F", run_id="run-empty", allow_network=False
            )
            assert fail_res["ok"] is False
            assert fail_res["generated"] is False

        # Seed 5+ years of weekday DB PriceBar rows (no network)
        daily = _make_synthetic_daily_panel(n_bdays=1320, seed=99)
        with Session() as session:
            bars = []
            for sym in LONG_TERM_SYMBOLS:
                ser = daily[sym]
                for dt, val in ser.items():
                    ts = datetime(dt.year, dt.month, dt.day, 0, 0, tzinfo=timezone.utc)
                    bars.append(
                        PriceBar(
                            symbol=sym,
                            date=ts,
                            open=float(val),
                            high=float(val * 1.01),
                            low=float(val * 0.99),
                            close=float(val),
                            volume=10000.0,
                            adj_close=float(val),
                        )
                    )
            session.bulk_save_objects(bars)
            session.commit()

        with Session() as session:
            ok_res = run_long_term_outlook_stage(
                session, symbol="HG=F", run_id="run-lt-99", allow_network=False
            )
            assert ok_res["ok"] is True
            assert ok_res["generated"] is True
            assert set(ok_res["horizons"].keys()) == {"20D", "60D", "120D"}

            row = session.query(LongTermOutlookSnapshot).one()
            assert row.symbol == "HG=F"
            assert row.run_id == "run-lt-99"
            parsed = LongTermOutlookResponse.model_validate(row.payload_json)
            assert parsed.status == "ok"
            assert parsed.data_window is not None
            assert parsed.data_window.fred_macro_enabled is False
    finally:
        engine.dispose()


def test_api_router_snapshot_only_and_unavailable_state(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    LongTermOutlookSnapshot.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(long_term_routes, "SessionLocal", Session)

    test_app = FastAPI()
    test_app.include_router(long_term_routes.long_term_router)
    client = TestClient(test_app)

    try:
        # 1. Empty table -> HTTP 200 clean unavailable contract
        resp_empty = client.get("/api/outlook/long-term/HG=F")
        assert resp_empty.status_code == 200
        data_empty = resp_empty.json()
        assert data_empty["status"] == "unavailable"
        assert data_empty["source"] == "unavailable"
        assert data_empty["horizons"] == {}

        from long_term.model import LongTermModelParams

        # 2. Seed persisted snapshot and verify HTTP handler serves it without calling generator
        daily = _make_synthetic_daily_panel(n_bdays=1250, seed=55)
        bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
        fast_params = LongTermModelParams(tree_iterations=60, mlp_epochs=10, mlp_seeds=(42,))
        validation = run_purged_walk_forward_suite(bundle.panel, n_folds=4, params=fast_params)
        payload = fit_and_predict_long_term_outlook(
            bundle, validation=validation, symbol="HG=F", params=fast_params
        )

        with Session() as session:
            session.add(
                LongTermOutlookSnapshot(
                    symbol="HG=F",
                    as_of_date=payload.as_of_date or "2026-11-20",
                    payload_json=payload.model_dump(mode="json"),
                    validation_json={
                        k: v.model_dump(mode="json") for k, v in payload.validation.items()
                    },
                    model_version="lt_structural_v1",
                    generated_at=datetime.now(timezone.utc),
                    run_id="api-test-run",
                )
            )
            session.commit()

        import long_term.service as lt_service

        def _forbid_inline(*_args, **_kwargs):
            raise AssertionError("HTTP router must never run inline outlook generation")

        monkeypatch.setattr(lt_service, "generate_long_term_outlook_report", _forbid_inline)

        # Also verifies canonicalization from COMEX:HG1! -> HG=F
        resp_ok = client.get("/api/outlook/long-term/COMEX:HG1!")
        assert resp_ok.status_code == 200
        body = resp_ok.json()
        assert body["status"] == "ok"
        assert body["source"] == "snapshot"
        assert body["symbol"] == "HG=F"
        assert set(body["horizons"].keys()) == {"20D", "60D", "120D"}
        assert set(body["validation"].keys()) == {"20D", "60D", "120D"}
        assert body["macro_scorecard"]["composite_stance"] in {"BULLISH", "NEUTRAL", "BEARISH"}
    finally:
        engine.dispose()


def test_metric_helpers_sanity():
    assert sharpe_hac(np.array([0.01, 0.01]), 12.0, 3) == 0.0
    assert quantile_crossing_rate(np.array([[0.0, 0.1, 0.2], [0.0, 0.3, 0.2]])) == pytest.approx(0.25)
    b = brier_multiclass(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([0, 1]))
    assert b == pytest.approx(0.0)


def test_dockerfile_copies_long_term_package():
    """Guard against HF Space / Docker startup ModuleNotFoundError for long_term."""
    from pathlib import Path

    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY ./long_term /code/long_term" in dockerfile


def test_physical_and_cot_strict_causality_and_fifth_pillar():
    from long_term.features import compute_macro_scorecard

    daily = _make_synthetic_daily_panel(n_bdays=900, seed=33)
    rng = np.random.default_rng(33)
    lme = pd.DataFrame(
        {
            "lme_stock_tonnes": 220000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=len(daily)))),
            "lme_cash_3m_spread_pct": rng.normal(-0.004, 0.006, size=len(daily)),
        },
        index=daily.index,
    )
    tuesdays = pd.date_range(daily.index.min(), daily.index.max(), freq="W-TUE")
    cot = pd.DataFrame(
        {
            "cot_mm_net_pct_oi": np.clip(np.cumsum(rng.normal(0.0, 0.02, size=len(tuesdays))), -0.35, 0.35),
            "cot_prod_net_pct_oi": np.clip(-0.1 - np.cumsum(rng.normal(0.0, 0.015, size=len(tuesdays))), -0.45, 0.1),
        },
        index=tuesdays,
    )

    # Verify _align_dated_frame_to_weekly works cleanly when date/report_date is a column (not index)
    lme_with_date_col = lme.reset_index().rename(columns={"index": "date"})
    cot_with_report_col = cot.reset_index().rename(columns={"index": "report_date"})
    bundle_col_check = build_long_term_feature_panel(
        daily, target_symbol="HG=F", lme_frame=lme_with_date_col, cot_frame=cot_with_report_col
    )
    assert bundle_col_check.physical_data_enabled is True
    assert bundle_col_check.cot_positioning_enabled is True

    bundle_orig = build_long_term_feature_panel(
        daily, target_symbol="HG=F", lme_frame=lme, cot_frame=cot
    )
    assert bundle_orig.physical_data_enabled is True
    assert bundle_orig.cot_positioning_enabled is True
    assert "physical_positioning" in compute_macro_scorecard(bundle_orig.panel).pillars

    cutoff_pos = 120
    cutoff_friday = bundle_orig.panel.index[cutoff_pos]

    lme_mut = lme.copy()
    lme_mut.loc[lme_mut.index >= cutoff_friday, "lme_stock_tonnes"] *= 4.0
    lme_mut.loc[lme_mut.index >= cutoff_friday, "lme_cash_3m_spread_pct"] += 0.25

    cot_mut = cot.copy()
    # Tuesday COT within 4-day publication lag before cutoff_friday must NOT leak into cutoff_friday
    cot_mut.loc[cot_mut.index >= cutoff_friday - pd.Timedelta(days=3), "cot_mm_net_pct_oi"] = -0.95
    cot_mut.loc[cot_mut.index >= cutoff_friday - pd.Timedelta(days=3), "cot_prod_net_pct_oi"] = 0.45

    bundle_mut = build_long_term_feature_panel(
        daily, target_symbol="HG=F", lme_frame=lme_mut, cot_frame=cot_mut
    )
    phys_cols = [
        c
        for c in (
            "lme_stock_chg4w",
            "lme_stock_chg12w",
            "lme_stock_z52",
            "lme_scarcity",
            "lme_stock_pctl_3y",
            "lme_roll_yield_ann",
            "lme_tightness_convex",
            "lme_stock_accel",
            "lme_cash_3m_spread_pct",
            "cot_mm_net_pct_oi",
            "cot_mm_net_chg4w",
            "cot_mm_flow_12w",
            "cot_mm_crowding_z156",
            "cot_mm_crowding_convex",
            "cot_spec_vs_prod_div",
        )
        if c in bundle_orig.panel.columns
    ]
    assert len(phys_cols) >= 13
    pd.testing.assert_frame_equal(
        bundle_orig.panel.iloc[: cutoff_pos + 1][phys_cols],
        bundle_mut.panel.iloc[: cutoff_pos + 1][phys_cols],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_cny_fallback_when_usdcnh_sparse_and_legacy_v1_schema_compat():
    daily = _make_synthetic_daily_panel(n_bdays=400, seed=77)
    # Simulate yfinance USDCNH=X returning only 1 valid row while CNY=X has full history
    daily["CNY=X"] = daily["USDCNH=X"].copy()
    daily["USDCNH=X"] = np.nan
    daily.iloc[-1, daily.columns.get_loc("USDCNH=X")] = 7.25

    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F")
    assert "usdcnh_ret12" in bundle.panel.columns
    assert bundle.panel["usdcnh_ret12"].notna().sum() >= 50

    # Legacy lt_structural_v1 snapshot without institutional_rating/v2 committee fields validates cleanly
    legacy_payload = {
        "status": "ok",
        "symbol": "HG=F",
        "as_of_date": "2026-11-20",
        "model_version": "lt_structural_v1",
        "source": "snapshot",
        "available_horizons": ["20D", "60D"],
        "default_horizon": "20D",
        "horizons": {
            "20D": {
                "horizon_key": "20D",
                "horizon_label": "1 Month (20D)",
                "horizon_days": 20,
                "horizon_weeks": 4,
                "reference_price": 4.9,
                "target_price_q50": 5.0,
                "expected_return": 0.02,
                "expected_return_pct": 2.0,
                "expected_log_return": 0.0198,
                "price_q10": 4.6,
                "price_q25": 4.8,
                "price_q75": 5.2,
                "price_q90": 5.4,
                "return_q10": -0.06,
                "return_q25": -0.02,
                "return_q75": 0.06,
                "return_q90": 0.10,
                "stance": "BULLISH",
                "prob_bullish": 0.52,
                "prob_neutral": 0.30,
                "prob_bearish": 0.18,
                "conviction": 0.55,
                "conviction_label": "HIGH",
                "regime_threshold_pct": 2.5,
                "components": {
                    "macro_ridge_return": 0.02,
                    "theta_damped_return": 0.015,
                    "macro_ridge_weight": 0.55,
                    "theta_weight": 0.45,
                    "realized_vol_annualized": 0.21,
                    "horizon_vol": 0.06,
                    "cqr_q10_width": 0.08,
                    "cqr_q90_width": 0.08,
                },
                "key_drivers": [],
            }
        },
        "validation": {},
    }
    parsed = LongTermOutlookResponse.model_validate(legacy_payload)
    assert parsed.horizons["20D"].institutional_rating is None
    assert parsed.horizons["20D"].components.catboost_return is None


def test_causal_shrinkage_alpha_uses_effective_sample_size_not_n_lock():
    from long_term.model import compute_causal_shrinkage_alpha

    rng = np.random.default_rng(123)
    y = rng.normal(0.0, 0.08, size=200)
    # Oracle predictor: must NOT collapse to min_alpha
    alpha_oracle = compute_causal_shrinkage_alpha(y, y, horizon_weeks=12, prior_blocks=6.0, min_alpha=0.55)
    assert alpha_oracle > 0.70

    # Zero / anti-correlated noise shrinks down to floor min_alpha=0.55 and never amplifies
    alpha_anti = compute_causal_shrinkage_alpha(y, -y, horizon_weeks=12, prior_blocks=6.0, min_alpha=0.55)
    assert alpha_anti == pytest.approx(0.55, abs=1e-9)

    # Attenuated positive-skill predictor restores amplitude instead of locking at min_alpha
    attenuated_r = 0.25 * y + rng.normal(0.0, 0.015, size=200)
    alpha_restored = compute_causal_shrinkage_alpha(
        y, attenuated_r, horizon_weeks=12, prior_blocks=6.0, min_alpha=0.55, max_alpha=1.20, target_magnitude_ratio=0.50
    )
    assert alpha_restored > 0.70


def test_causal_mrmr_zero_leakage_and_gated_split_cqr():
    from long_term.model import apply_gated_split_cqr, select_causal_mrmr_indices

    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, size=(120, 8))
    y = 0.6 * X[:, 2] - 0.3 * X[:, 5] + rng.normal(0.0, 0.2, size=120)
    idx_a = select_causal_mrmr_indices(X[:80], y[:80], top_k=4)
    # Mutate future rows strictly after train slice -> must yield identical indices
    X_mut = X.copy()
    X_mut[80:] *= 99.0
    y_mut = y.copy()
    y_mut[80:] *= -50.0
    idx_b = select_causal_mrmr_indices(X_mut[:80], y_mut[:80], top_k=4)
    assert idx_a == idx_b
    assert len(idx_a) == 4 and 2 in idx_a

    # Gated Split-CQR: steady ~80% past coverage passes through unmodified,
    # whereas a recent 12-week regime shock wakes up recency-weighted NexCP CQR
    n_past = 60
    s_past = np.full(n_past, 0.05)
    y_past_ok = np.array([0.20 if (i % 5 == 0) else 0.01 for i in range(n_past)], dtype=np.float64)
    q_past_ok = np.repeat(np.array([[-0.064, -0.032, 0.0, 0.032, 0.064]]), n_past, axis=0)
    q_live = np.array([[-0.064, -0.032, 0.0, 0.032, 0.064]])
    q_pass, applied_pass, _ = apply_gated_split_cqr(q_live, np.array([0.05]), y_past_ok, q_past_ok, s_past)
    assert applied_pass is False
    np.testing.assert_allclose(q_pass, q_live)

    # Recent tail shock (48 calm weeks followed by 12 consecutive misses) activates recency-weighted CQR
    y_past_shock = np.concatenate([np.full(48, 0.01), np.full(12, 0.14)])
    q_shock, applied_shock, adj_shock = apply_gated_split_cqr(
        q_live, np.array([0.05]), y_past_shock, q_past_ok, s_past, half_life_weeks=52.0
    )
    assert applied_shock is True
    assert adj_shock > 0.0
    assert (q_shock[0, 4] - q_shock[0, 0]) > (q_live[0, 4] - q_live[0, 0])

    # Under-covered ~50% past coverage activates Split-CQR and widens intervals
    y_past_bad = np.concatenate([rng.normal(0.0, 0.01, 30), np.full(30, 0.15)])
    q_wide, applied_wide, adj_z = apply_gated_split_cqr(q_live, np.array([0.05]), y_past_bad, q_past_ok, s_past)
    assert applied_wide is True
    assert adj_z > 0.5
    assert (q_wide[0, 4] - q_wide[0, 0]) > (q_live[0, 4] - q_live[0, 0])


def test_select_model_features_prefers_structural_core_when_available_and_fails_open():
    from long_term.model import (
        LEADING_20D_CORE,
        LEADING_120D_CORE,
        LEADING_20D_NEW_MARKERS,
        LEADING_120D_NEW_MARKERS,
        MODEL_FEATURES,
        STRUCTURAL_CORE_FEATURES,
        TACTICAL_STRUCTURAL_FEATURES,
        select_model_features,
    )

    daily = _make_synthetic_daily_panel(n_bdays=900, seed=31)
    fred = _make_synthetic_fred(daily.index, seed=31)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=fred)

    # Synthetic FRED omits INDPRO, LME/COT missing -> should still resolve cleanly (or fall back to MODEL_FEATURES)
    f60 = select_model_features(bundle.panel, horizon_weeks=12)
    assert len(f60) >= 6

    # Enriched panel: 20D uses LEADING_20D_CORE, 60D uses STRUCTURAL_CORE_FEATURES, 120D uses LEADING_120D_CORE
    enriched = bundle.panel.copy()
    for col in (*STRUCTURAL_CORE_FEATURES, *LEADING_20D_CORE, *LEADING_120D_CORE):
        if col not in enriched.columns:
            enriched[col] = np.linspace(-1.0, 1.0, len(enriched))
    assert select_model_features(enriched, horizon_weeks=26) == list(LEADING_120D_CORE)
    assert select_model_features(enriched, horizon_weeks=12) == list(STRUCTURAL_CORE_FEATURES)
    assert select_model_features(enriched, horizon_weeks=4) == list(LEADING_20D_CORE)

    # Legacy panel without new leading feeds fails open cleanly to STRUCTURAL_CORE / TACTICAL_STRUCTURAL
    legacy_panel = enriched.drop(
        columns=[c for c in (*LEADING_20D_NEW_MARKERS, *LEADING_120D_NEW_MARKERS) if c in enriched.columns]
    )
    assert select_model_features(legacy_panel, horizon_weeks=26) == list(STRUCTURAL_CORE_FEATURES)
    assert select_model_features(legacy_panel, horizon_weeks=4) == list(TACTICAL_STRUCTURAL_FEATURES)
    # Unspecified horizon preserves full MODEL_FEATURES selection
    f_all = select_model_features(enriched)
    assert len(f_all) > len(STRUCTURAL_CORE_FEATURES)
    assert set(f_all).issubset(set(MODEL_FEATURES))


def test_horizon_presentation_edge_gate_and_valuation_regime():
    from long_term.model import build_invalidation_trigger, resolve_horizon_presentation
    from long_term.schemas import LongTermDriverItem, LongTermValidationSummary

    def _summary(
        mae0: float,
        sharpe: float,
        da: float = 0.54,
        noda: float = 0.56,
        mag_ratio: Optional[float] = 0.48,
        sized_sharpe: Optional[float] = None,
    ) -> LongTermValidationSummary:
        return LongTermValidationSummary(
            horizon_key="60D",
            horizon_weeks=12,
            purge_gap_weeks=12,
            annualisation=4.0,
            n_folds=5,
            n_purged_oos_samples=400,
            n_non_overlapping_samples=33,
            directional_accuracy=da,
            non_overlapping_da=noda,
            mae_vs_naive_zero=mae0,
            mae_vs_theta=0.99,
            theta_directional_accuracy=0.52,
            sharpe_ratio=sharpe,
            non_overlapping_sharpe=sharpe,
            pi80_coverage=0.80,
            pi50_coverage=0.50,
            pinball_loss_mean=0.025,
            pinball_skill_vs_empirical=0.02,
            brier_score=0.65,
            regime_accuracy=0.45,
            quantile_crossing_rate=0.0,
            magnitude_ratio=mag_ratio,
            sized_sharpe_ratio=sized_sharpe,
            folds=[],
        )

    # 1. Passing 60D OOS edge (including MAE/0 <= 1.08 with healthy magnitude_ratio >= 0.25) keeps point target
    dm_ok, vr_bull = resolve_horizon_presentation(12, 0.04, 0.10, 0.20, 0.45, _summary(1.03, 0.13, mag_ratio=0.48))
    assert dm_ok == "target_price"
    assert vr_bull == "UNDERVALUED"

    # 2. Failing OOS MAE > 1.05, negative Sharpe without CRPS edge, or collapsed benchmaxxing MagR < 0.08 gates 60D into regime valuation
    dm_mae, vr_bear = resolve_horizon_presentation(12, -0.04, 0.10, 0.45, 0.20, _summary(1.12, 0.10))
    assert dm_mae == "regime_valuation"
    assert vr_bear == "OVERVALUED"

    dm_collapsed, _ = resolve_horizon_presentation(12, 0.01, 0.10, 0.30, 0.35, _summary(0.98, 0.15, mag_ratio=0.05))
    assert dm_collapsed == "regime_valuation"

    dm_bad_crps, _ = resolve_horizon_presentation(
        12,
        0.02,
        0.10,
        0.25,
        0.40,
        _summary(0.98, 0.15, mag_ratio=0.30).model_copy(update={"crps_skill": -0.06}),
    )
    assert dm_bad_crps == "regime_valuation"

    dm_sh, vr_flat = resolve_horizon_presentation(12, 0.002, 0.10, 0.25, 0.26, _summary(0.98, -0.05))
    assert dm_sh == "regime_valuation"
    assert vr_flat == "FAIR_VALUE"

    # 3. 120D (26W) always uses structural regime valuation even with strong OOS edge
    dm_120, _ = resolve_horizon_presentation(26, 0.05, 0.15, 0.20, 0.40, _summary(0.97, 0.15, 0.56, 0.62))
    assert dm_120 == "regime_valuation"

    # 4. Invalidation trigger grounds both level and top factor
    drv = LongTermDriverItem(
        feature="lme_scarcity",
        label="LME Scarcity Index",
        pillar="physical_positioning",
        z_score=-1.2,
        contribution_return=-0.01,
        direction="BEARISH",
    )
    trig = build_invalidation_trigger("BEARISH", "OVERVALUED", 5.10, 5.82, -0.08, 0.04, [drv])
    assert "$5.82" in trig
    assert "+4.0%" in trig
    assert "LME Scarcity Index" in trig


def test_20d_consensus_hold_zone_gate_and_dispersion_preservation(monkeypatch):
    from long_term.model import (
        EnsemblePrediction,
        HORIZONS,
        LongTermModelParams,
        build_horizon_frame,
        compute_theta_components,
        forecast_horizon,
        select_model_features,
    )

    daily = _make_synthetic_daily_panel(n_bdays=900, seed=41)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    panel = bundle.panel
    spec = HORIZONS["20D"]
    features = select_model_features(panel, horizon_weeks=spec.weeks)
    theta = compute_theta_components(panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)
    params = LongTermModelParams(
        tree_iterations=60, mlp_epochs=8, mlp_seeds=(42,), consensus_gate_20d_min_agreement=0.70
    )

    # Low consensus (< 0.70) must force 20D into an honest NEUTRAL Hold Zone even with bullish point tilt
    def _mock_predict_low(*_args, **_kwargs):
        return EnsemblePrediction(
            median=np.array([0.025]),
            raw_median=np.array([0.025]),
            ridge=np.array([0.04]),
            theta=np.array([-0.03]),
            quantiles=np.array([[-0.03, -0.005, 0.025, 0.055, 0.085]]),
            proba=np.array([[0.15, 0.25, 0.60]]),
            sigma_h=np.array([0.05]),
            catboost=np.array([0.02]),
            tabm_quantile=np.array([0.03]),
            consensus_agreement=np.array([0.48]),
            dispersion_scale=np.array([1.0]),
        )

    import long_term.model as lt_model

    monkeypatch.setattr(lt_model, "predict_ensemble", _mock_predict_low)
    fc_low = forecast_horizon(panel, spec, features, theta, bundle.as_of_date, params=params)
    assert fc_low is not None
    assert fc_low.stance == "NEUTRAL"
    assert fc_low.institutional_rating == "NEUTRAL"
    assert fc_low.valuation_regime == "FAIR_VALUE"
    assert fc_low.conviction <= 0.19 + 1e-6
    assert fc_low.conviction_label == "LOW"
    assert fc_low.components.consensus_agreement == pytest.approx(0.48, abs=1e-4)

    # High consensus (>= 0.70) preserves directional BULLISH call
    def _mock_predict_high(*_args, **_kwargs):
        return EnsemblePrediction(
            median=np.array([0.035]),
            raw_median=np.array([0.035]),
            ridge=np.array([0.03]),
            theta=np.array([0.025]),
            quantiles=np.array([[-0.02, 0.005, 0.035, 0.065, 0.095]]),
            proba=np.array([[0.12, 0.22, 0.66]]),
            sigma_h=np.array([0.05]),
            catboost=np.array([0.03]),
            tabm_quantile=np.array([0.04]),
            consensus_agreement=np.array([0.92]),
            dispersion_scale=np.array([1.0]),
        )

    monkeypatch.setattr(lt_model, "predict_ensemble", _mock_predict_high)
    fc_high = forecast_horizon(panel, spec, features, theta, bundle.as_of_date, params=params)
    assert fc_high is not None
    assert fc_high.stance == "BULLISH"
    assert fc_high.institutional_rating == "STRONG_OVERWEIGHT"
    assert fc_high.components.consensus_agreement == pytest.approx(0.92, abs=1e-4)
    # Keep unused build_horizon_frame import explicitly referenced for static analyzers
    assert build_horizon_frame(panel, spec, features).spec.key == "20D"


def test_load_long_term_weekly_panel_aligns_target_only_with_db(monkeypatch):
    import long_term.features as lt_feat

    dates_yf = pd.bdate_range("2020-01-03", periods=400)
    dates_db = dates_yf[-40:]

    yf_df = pd.DataFrame(
        {
            "HG=F": np.full(len(dates_yf), 5.517),
            "DX-Y.NYB": np.full(len(dates_yf), 100.0),
            "FCX": np.full(len(dates_yf), 44.0),
            "COPX": np.full(len(dates_yf), 40.0),
            "GXC": np.full(len(dates_yf), 75.0),
            "CL=F": np.full(len(dates_yf), 70.0),
            "GC=F": np.full(len(dates_yf), 2500.0),
            "FXA": np.full(len(dates_yf), 65.0),
            "XME": np.full(len(dates_yf), 55.0),
        },
        index=dates_yf,
    )
    db_df = pd.DataFrame(
        {
            "HG=F": np.full(len(dates_db), 5.6005),
            "FCX": np.full(len(dates_db), 99.0),  # stale unadjusted DB equity must NOT overwrite yfinance
            "COPX": np.full(len(dates_db), 88.0),
        },
        index=dates_db,
    )

    captured: dict[str, pd.DataFrame] = {}

    def _fake_build(daily_panel, *, target_symbol="HG=F", **_kw):
        captured["panel"] = daily_panel.copy()
        return lt_feat.LongTermPanelBundle(
            panel=pd.DataFrame({"target_price": [float(daily_panel[target_symbol].iloc[-1])]}),
            target_symbol=target_symbol,
            feature_columns=[],
            as_of_date=str(daily_panel.index[-1].date()),
            start_date=str(daily_panel.index[0].date()),
            end_date=str(daily_panel.index[-1].date()),
            weekly_bars=1,
            years_covered=1.5,
            fred_macro_enabled=False,
            symbols_used=[target_symbol],
        )

    monkeypatch.setattr(lt_feat, "fetch_yfinance_daily_panel", lambda *_a, **_kw: yf_df.copy())
    monkeypatch.setattr(lt_feat, "load_db_daily_panel", lambda *_a, **_kw: db_df.copy())
    monkeypatch.setattr(lt_feat, "fetch_fred_macro_frames", lambda *_a, **_kw: None)
    monkeypatch.setattr(lt_feat, "build_long_term_feature_panel", _fake_build)

    bundle = lt_feat.load_long_term_weekly_panel(session=None, target_symbol="HG=F", allow_network=True)
    merged = captured["panel"]
    # Target HG=F aligns to DB canonical close on overlapping dates while keeping pre-DB history
    assert bundle.panel["target_price"].iloc[-1] == pytest.approx(5.6005)
    assert merged.loc[dates_yf[0], "HG=F"] == pytest.approx(5.517)
    assert merged.loc[dates_db[-1], "HG=F"] == pytest.approx(5.6005)
    # Equities remain yfinance-authoritative (no dividend/split seam)
    assert merged.loc[dates_db[-1], "FCX"] == pytest.approx(44.0)
    assert merged.loc[dates_db[-1], "COPX"] == pytest.approx(40.0)


def test_invalidation_trigger_selects_thesis_aligned_driver():
    from long_term.model import build_invalidation_trigger
    from long_term.schemas import LongTermDriverItem

    bull_drv = LongTermDriverItem(
        feature="hg_sma40w_ratio",
        label="Copper vs 40W Trend",
        pillar="trend_structure",
        z_score=-0.8,
        contribution_return=0.009,
        direction="BULLISH",
    )
    bear_drv = LongTermDriverItem(
        feature="audusd_vs_hg_z52",
        label="AUD/USD vs Copper 52W Z",
        pillar="cross_asset_confirmation",
        z_score=0.9,
        contribution_return=-0.006,
        direction="BEARISH",
    )
    # BEARISH thesis skips opposing BULLISH top driver and selects first BEARISH driver
    trig_bear = build_invalidation_trigger(
        "BEARISH", "OVERVALUED", 5.23, 5.78, -0.055, 0.044, [bull_drv, bear_drv]
    )
    assert "AUD/USD vs Copper 52W Z" in trig_bear
    assert "Copper vs 40W Trend" not in trig_bear

    # BULLISH thesis skips opposing BEARISH top driver and selects first BULLISH driver
    trig_bull = build_invalidation_trigger(
        "BULLISH", "UNDERVALUED", 5.23, 5.78, -0.055, 0.044, [bear_drv, bull_drv]
    )
    assert "Copper vs 40W Trend" in trig_bull
    assert "AUD/USD vs Copper 52W Z" not in trig_bull


def test_driver_items_uses_active_committee_when_ridge_zero_and_true_weight_on_120d():
    from long_term.model import (
        HORIZONS,
        LongTermModelParams,
        _driver_items,
        build_horizon_frame,
        compute_theta_components,
        fit_ensemble,
        select_model_features,
    )

    daily = _make_synthetic_daily_panel(n_bdays=1250, seed=63)
    fred = _make_synthetic_fred(daily.index, seed=63)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=fred)
    panel = bundle.panel
    theta = compute_theta_components(panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)
    params = LongTermModelParams(tree_iterations=60, mlp_epochs=10, mlp_seeds=(42,))

    # 120D has v5 ridge weight 0.30 (must NOT scale by stale 0.05)
    assert params.effective_ridge_weight(26) == pytest.approx(0.30, abs=1e-9)
    assert params.effective_ridge_weight(4) == pytest.approx(0.30, abs=1e-9)
    assert params.effective_ridge_weight(12) == pytest.approx(0.0, abs=1e-9)

    spec120 = HORIZONS["120D"]
    f120 = select_model_features(panel, params, horizon_weeks=spec120.weeks)
    fr120 = build_horizon_frame(panel, spec120, f120)
    fit120 = fit_ensemble(fr120, np.where(fr120.trainable)[0], theta, params)
    last = len(panel) - 1
    sig120 = float(panel["sigma_w"].iloc[last] * np.sqrt(spec120.weeks))
    drv_default = _driver_items(fit120, fr120.X[last], sig120, params, spec120.weeks)
    drv_explicit = _driver_items(
        fit120, fr120.X[last], sig120, params, spec120.weeks, ridge_weight=0.30
    )
    assert len(drv_default) > 0
    assert abs(drv_default[0].contribution_return) == pytest.approx(
        abs(drv_explicit[0].contribution_return), rel=1e-4, abs=1e-6
    )

    # 60D has v5 ridge weight 0.00 -> uses active LightGBM + TabM contributions instead of Ridge
    spec60 = HORIZONS["60D"]
    f60 = select_model_features(panel, params, horizon_weeks=spec60.weeks)
    fr60 = build_horizon_frame(panel, spec60, f60)
    fit60 = fit_ensemble(fr60, np.where(fr60.trainable)[0], theta, params)
    sig60 = float(panel["sigma_w"].iloc[last] * np.sqrt(spec60.weeks))
    pool60 = fr60.pool_X[last] if fr60.pool_X is not None else fr60.X[last]
    # Zero out Ridge weights to prove 60D drivers do NOT come from Ridge
    fit60.ridge.model.coef_[:] = 0.0
    drv60 = _driver_items(
        fit60,
        fr60.X[last],
        sig60,
        params,
        spec60.weeks,
        pool_row=pool60,
        ridge_weight=0.0,
        lgbm_weight=0.55,
        tabm_weight=0.30,
    )
    assert len(drv60) > 0
    assert any(abs(d.contribution_return) > 1e-6 for d in drv60)


def test_backtest_recomputes_proba_from_post_cqr_quantiles():
    from long_term.backtest import run_horizon_walk_forward
    from long_term.model import (
        HORIZONS,
        LongTermModelParams,
        _quantiles_to_3class_proba,
        build_horizon_frame,
        compute_theta_components,
        fit_causal_proba_calibration,
        select_model_features,
    )

    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=81)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    panel = bundle.panel
    spec = HORIZONS["60D"]
    params = LongTermModelParams(tree_iterations=60, mlp_epochs=8, mlp_seeds=(42,), logit_weight=0.0)
    feats = select_model_features(panel, params, horizon_weeks=spec.weeks)
    frame = build_horizon_frame(panel, spec, feats)
    theta = compute_theta_components(panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)

    res = run_horizon_walk_forward(frame, theta, params=params, n_folds=4)
    assert res is not None
    oof = res.oof_frame
    q_cal = oof[["q10", "q25", "q50", "q75", "q90"]].to_numpy(dtype=np.float64)
    actual = oof[["p_bear", "p_neut", "p_bull"]].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-6)
    assert 0.40 <= res.oof_proba_loc_scale <= 1.15
    assert 0.72 <= res.oof_proba_sigma_scale <= 1.30
    # Verify final causal calibration parameters match fit_causal_proba_calibration on post-CQR quantiles
    final_tr_ss = float(oof["train_sigma_scale"].iloc[-1])
    exp_ls, exp_ss = fit_causal_proba_calibration(
        oof["y"].to_numpy(dtype=np.float64),
        q_cal,
        oof["sigma_h"].to_numpy(dtype=np.float64),
        params.regime_k,
        horizon_weeks=spec.weeks,
        default_sigma_scale=final_tr_ss,
    )
    assert res.oof_proba_loc_scale == pytest.approx(exp_ls, abs=1e-6)
    assert res.oof_proba_sigma_scale == pytest.approx(exp_ss, abs=1e-6)
    # Initial pre-calibration rows use train-derived analytical kurtosis scale
    expected_head = _quantiles_to_3class_proba(
        q_cal[:5],
        oof["sigma_h"].to_numpy(dtype=np.float64)[:5],
        params.regime_k,
        loc_scale=0.60,
        sigma_scale=float(oof["train_sigma_scale"].iloc[0]),
    )
    np.testing.assert_allclose(actual[:5], expected_head, rtol=1e-6, atol=1e-6)


def test_long_term_asymmetry_bounds_committee_drivers_fold_causality_and_overlap_cqr():
    from long_term.backtest import run_purged_walk_forward_suite
    from long_term.model import (
        HORIZONS,
        LongTermModelParams,
        _bounded_upside_downside_ratio,
        _driver_items,
        apply_gated_split_cqr,
        build_horizon_frame,
        compute_theta_components,
        fit_ensemble,
        select_candidate_feature_universe,
    )

    # 1) Asymmetry ratio never explodes or turns negative on extreme bull/bear bands
    assert _bounded_upside_downside_ratio(5.80, 4.50, 5.00) == pytest.approx(0.80 / 0.50, abs=1e-4)
    extreme_bull = _bounded_upside_downside_ratio(5.80, 5.10, 5.00)
    extreme_bear = _bounded_upside_downside_ratio(4.90, 4.20, 5.00)
    assert 1.0 < extreme_bull <= 20.0
    assert 0.05 <= extreme_bear < 1.0

    # 2) Active committee key_drivers include CatBoost + TabM + Ridge on 20D (non-zero even when Ridge=0)
    daily = _make_synthetic_daily_panel(n_bdays=1150, seed=91)
    fred = _make_synthetic_fred(daily.index, seed=91)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=fred)
    panel = bundle.panel
    theta = compute_theta_components(panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)
    params = LongTermModelParams(tree_iterations=40, mlp_epochs=8, mlp_seeds=(42,))

    spec20 = HORIZONS["20D"]
    cand20 = select_candidate_feature_universe(panel, horizon_weeks=spec20.weeks)
    fr20 = build_horizon_frame(panel, spec20, cand20)
    fit20 = fit_ensemble(fr20, np.where(fr20.trainable)[0], theta, params)
    last = len(panel) - 1
    sig20 = float(panel["sigma_w"].iloc[last] * np.sqrt(spec20.weeks))
    pool20 = fr20.pool_X[last] if fr20.pool_X is not None else fr20.X[last]
    fit20.ridge.model.coef_[:] = 0.0
    drv20 = _driver_items(
        fit20,
        fr20.X[last],
        sig20,
        params,
        spec20.weeks,
        pool_row=pool20,
        ridge_weight=0.25,
        catboost_weight=0.30,
        tabm_weight=0.45,
    )
    assert len(drv20) > 0
    assert any(abs(d.contribution_return) > 1e-6 for d in drv20)

    # 3) Fold-causal feature selection: blanking a feature to NaN strictly in the future tail
    # must NOT alter fold 0 OOF predictions (zero future-to-past selection leakage).
    res_clean = run_purged_walk_forward_suite(panel, n_folds=4, params=params)
    assert "60D" in res_clean
    f0_end_pos = int(res_clean["60D"].oof_frame.loc[res_clean["60D"].oof_frame["fold"] == 0, "pos"].max())
    panel_mut = panel.copy()
    if "real_yield_10y" in panel_mut.columns:
        panel_mut.iloc[f0_end_pos + 1 :, panel_mut.columns.get_loc("real_yield_10y")] = np.nan
    res_mut = run_purged_walk_forward_suite(panel_mut, n_folds=4, params=params)
    p0_clean = res_clean["60D"].oof_frame.loc[res_clean["60D"].oof_frame["fold"] == 0, "pred_raw"].to_numpy()
    p0_mut = res_mut["60D"].oof_frame.loc[res_mut["60D"].oof_frame["fold"] == 0, "pred_raw"].to_numpy()
    np.testing.assert_allclose(p0_clean, p0_mut, atol=1e-10)

    # 4) Overlap-aware NexCP Split-CQR produces more conservative (higher) adj_z for H=26 vs H=1
    rng = np.random.default_rng(123)
    n_cal = 120
    s_past = np.full(n_cal, 0.05)
    q_past = np.tile(np.array([-0.04, -0.02, 0.0, 0.02, 0.04]), (n_cal, 1))
    y_past = rng.normal(0.0, 0.075, size=n_cal)  # under-covered (~40% < 75%)
    q_live = np.array([[-0.04, -0.02, 0.0, 0.02, 0.04]])
    _, app1, adj1 = apply_gated_split_cqr(q_live, np.array([0.05]), y_past, q_past, s_past, overlap_weeks=1)
    _, app26, adj26 = apply_gated_split_cqr(q_live, np.array([0.05]), y_past, q_past, s_past, overlap_weeks=26)
    assert app1 is True and app26 is True
    assert adj26 >= adj1 - 1e-9


def test_comex_lme_arb_seasonality_zero_leakage_and_scorecard_inversion():
    """Verify COMEX-LME arb + season_sin causality and extreme backwardation squeeze flip."""
    from long_term.features import compute_macro_scorecard

    daily = _make_synthetic_daily_panel(n_bdays=900, seed=77)
    rng = np.random.default_rng(77)
    lme_3m = daily["HG=F"].to_numpy(dtype=np.float64) * 2204.62262 * (
        1.0 + rng.normal(0.0, 0.008, size=len(daily))
    )
    spread = rng.normal(0.001, 0.003, size=len(daily))
    # Force acute backwardation (>= +0.8%) on the final bar to test squeeze-exhaustion inversion.
    spread[-5:] = 0.014
    lme_frame = pd.DataFrame(
        {
            "lme_stock_tonnes": 150000.0 + np.cumsum(rng.normal(0.0, 1200.0, size=len(daily))),
            "lme_cash_3m_spread_pct": spread,
            "lme_3m_usd_t": lme_3m,
        },
        index=daily.index,
    )

    bundle_orig = build_long_term_feature_panel(daily, target_symbol="HG=F", lme_frame=lme_frame)
    assert bundle_orig.physical_data_enabled is True
    for col in ("comex_lme_arb", "comex_lme_arb_chg4w", "comex_lme_arb_z52", "season_sin"):
        assert col in bundle_orig.feature_columns

    cutoff_pos = 120
    cutoff_friday = bundle_orig.panel.index[cutoff_pos]
    mut_daily = daily.copy()
    mut_daily.loc[mut_daily.index > cutoff_friday, "HG=F"] *= 2.5
    mut_lme = lme_frame.copy()
    mut_lme.loc[mut_lme.index >= cutoff_friday, "lme_3m_usd_t"] *= 0.4
    bundle_mut = build_long_term_feature_panel(mut_daily, target_symbol="HG=F", lme_frame=mut_lme)
    cols = ["comex_lme_arb", "comex_lme_arb_chg4w", "comex_lme_arb_z52", "season_sin"]
    pd.testing.assert_frame_equal(
        bundle_orig.panel.iloc[: cutoff_pos + 1][cols],
        bundle_mut.panel.iloc[: cutoff_pos + 1][cols],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    card = compute_macro_scorecard(bundle_orig.panel)
    phys = card.pillars["physical_positioning"]
    metrics_by_name = {m.name: m for m in phys.metrics}
    assert metrics_by_name["LME Cash–3M Spread"].signal == "BEARISH"
    assert "COMEX–LME Arb (4W Chg)" in metrics_by_name


def test_fred_api_key_resolves_from_settings_and_lt_params_defaults(monkeypatch):
    """Ensure FRED_API_KEY falls back to app.settings and 20D/60D defaults match v5+ upgrade."""
    import types
    import app.settings as app_settings
    from long_term.features import _resolve_fred_api_key
    from long_term.model import LongTermModelParams

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(
        app_settings,
        "get_settings",
        lambda: types.SimpleNamespace(fred_api_key="settings-fred-key"),
    )
    assert _resolve_fred_api_key() == "settings-fred-key"

    params = LongTermModelParams()
    assert params.consensus_dispersion_gamma_60d == 0.0
    assert params.effective_ridge_weight(4) == 0.30
    assert params.normalized_v3_weights(4) == (0.50, 0.00, 0.20, 0.00, 0.30, 0.00)
    assert params.normalized_v3_weights(12) == (0.30, 0.00, 0.55, 0.00, 0.00, 0.15)
    assert params.normalized_v3_weights(26) == (0.35, 0.00, 0.35, 0.00, 0.30, 0.00)


def test_macro_scorecard_v2_weights_modern_drivers_and_arb_polarity():
    """Scorecard v2 uses 30/25/20/15/10 weights, drops inverted WTI, includes real-yield level & AI/SMH."""
    from long_term.features import compute_macro_scorecard

    idx = pd.date_range("2023-01-06", periods=60, freq="W-FRI")
    base = pd.DataFrame(
        {
            "hg_sma40w_ratio": np.zeros(60),
            "hg_sma10w_ratio": np.zeros(60),
            "hg_dd52": np.zeros(60),
            "hg_vol26": np.full(60, 0.20),
            "dxy_ret26": np.zeros(60),
            "real_yield_chg12": np.zeros(60),
            "real_yield_10y": np.full(60, 2.85),
            "hyg_ret12": np.full(60, 0.03),
            "nfci_chg26w": np.full(60, -0.20),
            "fxa_ret26": np.zeros(60),
            "gxc_ret12": np.zeros(60),
            "cl_ret12": np.full(60, -0.15),
            "usdcnh_ret12": np.zeros(60),
            "smh_vs_hg_12w": np.full(60, 0.14),
            "ewy_vs_hg_12w": np.full(60, 0.08),
            "oecd_cn_cli_chg12w": np.full(60, 0.40),
            "miners_vs_hg_12w": np.zeros(60),
            "copx_vs_hg_12w": np.zeros(60),
            "xme_vs_hg_12w": np.zeros(60),
            "hg_gc_ret12": np.zeros(60),
            "lme_stock_chg12w": np.full(60, -0.18),
            "lme_stock_pctl_3y": np.full(60, 0.20),
            "lme_cash_3m_spread_pct": np.full(60, 0.004),
            "comex_lme_arb_chg4w": np.full(60, -0.012),
            "comex_lme_arb_z52": np.full(60, 0.2),
            "cot_mm_net_pct_oi": np.full(60, 0.08),
            "cot_mm_crowding_z156": np.full(60, 0.5),
            "cot_spec_vs_prod_div": np.full(60, 0.05),
        },
        index=idx,
    )
    card = compute_macro_scorecard(base)
    china_names = {m.name for m in card.pillars["china_industrial_demand"].metrics}
    assert "WTI Crude 12W Impulse" not in china_names
    assert "AI / Semis CapEx vs HG (12W)" in china_names
    assert "Korea Exports (EWY) vs HG (12W)" in china_names
    assert "OECD China CLI 12W Chg" in china_names

    # 10Y real yield level (2.85%) genuinely lowers USD & Macro score vs low real yield (0.50%).
    low_ry = base.copy()
    low_ry["real_yield_10y"] = 0.50
    assert compute_macro_scorecard(low_ry).pillars["usd_macro"].score > card.pillars["usd_macro"].score

    # Moderate negative COMEX-LME arb is no longer falsely labeled BULLISH; >=2 sigma flips BEARISH.
    phys_metrics = {m.name: m for m in card.pillars["physical_positioning"].metrics}
    assert phys_metrics["COMEX–LME Arb (4W Chg)"].signal != "BULLISH"
    assert "LME Stock 3Y Percentile" in phys_metrics
    assert "Spec vs Producer Divergence" in phys_metrics

    stretched = base.copy()
    stretched.iloc[-1, stretched.columns.get_loc("comex_lme_arb_chg4w")] = 0.04
    stretched.iloc[-1, stretched.columns.get_loc("comex_lme_arb_z52")] = 2.6
    stretched_card = compute_macro_scorecard(stretched)
    stretched_phys = {m.name: m for m in stretched_card.pillars["physical_positioning"].metrics}
    assert stretched_phys["COMEX–LME Arb (4W Chg)"].signal == "BEARISH"

    # Weighted composite (30/25/20/15/10) must match exactly.
    expected = (
        0.30 * card.pillars["physical_positioning"].score
        + 0.25 * card.pillars["china_industrial_demand"].score
        + 0.20 * card.pillars["usd_macro"].score
        + 0.15 * card.pillars["cross_asset_confirmation"].score
        + 0.10 * card.pillars["trend_structure"].score
    )
    assert abs(card.composite_score - round(expected, 4)) <= 1e-3


