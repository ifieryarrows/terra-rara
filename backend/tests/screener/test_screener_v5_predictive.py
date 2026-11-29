"""Unit tests for Screener v5 predictive lead discovery, dual-track OOS gating, and seed hygiene."""

from __future__ import annotations

import csv
import pathlib
from datetime import date

import numpy as np
import pandas as pd

from screener.contracts.universe import (
    FilterParameters,
    LibVersions,
    UniverseMeta,
    UniverseOutput,
    UniverseSummary,
    UniverseSymbol,
)
from screener.core.config import AnalysisConfig, ScreenerConfig
from screener.feature_screener.evaluator import Evaluator
from screener.feature_screener.lead_lag import apply_frozen_predictive_lead, discover_predictive_lead
from screener.feature_screener.orchestrator import FeatureScreener

BACKEND_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_universe(symbols: list[tuple[str, str]]) -> UniverseOutput:
    universe_rows = [UniverseSymbol(ticker="HG=F", canonical_ticker="HG=F", category="target", status="included")]
    for ticker, category in symbols:
        universe_rows.append(
            UniverseSymbol(ticker=ticker, canonical_ticker=ticker, category=category, status="included")
        )
    return UniverseOutput(
        meta=UniverseMeta(
            run_id="univ-20261129-test5",
            generated_at="2026-11-29T00:00:00Z",
            config_hash="sha256:0123456789abcdef",
            lib_versions=LibVersions(python="3.12"),
        ),
        sources=[],
        filter_parameters=FilterParameters(min_history_days=365, min_coverage_pct=80.0, frequency="W-FRI"),
        summary=UniverseSummary(total_candidates=len(universe_rows), included=len(universe_rows), excluded=0),
        universe=universe_rows,
        content_fingerprint="sha256:0123456789abcdef",
        output_fingerprint="sha256:0123456789abcdef",
    )


def test_discover_predictive_lead_recovers_strict_positive_lag_spearman() -> None:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-03", periods=280, freq="W-FRI")
    leader = pd.Series(rng.normal(0.0, 0.03, size=len(idx)), index=idx)
    # Target depends purely on leader shifted by +2 weeks (zero contemporaneous overlap)
    target = leader.shift(2).fillna(0.0) * 0.85 + pd.Series(rng.normal(0.0, 0.015, size=len(idx)), index=idx)

    is_target = target.iloc[:210]
    is_leader = leader.iloc[:210]
    oos_target = target.iloc[210:]
    oos_leader = leader.iloc[210:]

    is_res = discover_predictive_lead(is_target, is_leader, "SMH", max_lag=4, min_obs=50)
    assert is_res.valid
    assert is_res.best_lag == 2
    assert is_res.best_corr is not None and is_res.best_corr > 0.65

    oos_res = apply_frozen_predictive_lead(oos_target, oos_leader, "SMH", frozen_lag=is_res.best_lag)
    assert oos_res["error"] is None
    assert oos_res["lag_corr_at_frozen"] > 0.60
    assert is_res.best_corr * oos_res["lag_corr_at_frozen"] > 0


def test_screener_v5_selects_predictive_leads_orthogonal_categories_and_caps_miners() -> None:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2021-01-01", periods=260, freq="W-FRI")

    # Independent signals driving copper so orthogonal categories don't trigger pairwise redundancy
    smh_ret = pd.Series(rng.normal(0.0, 0.03, size=len(idx)), index=idx)
    ewy_ret = pd.Series(rng.normal(0.0, 0.025, size=len(idx)), index=idx)
    hyg_ret = pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx)
    cat_ret = pd.Series(rng.normal(0.0, 0.025, size=len(idx)), index=idx)
    dxy_ret = pd.Series(rng.normal(0.0, 0.015, size=len(idx)), index=idx)
    clf_ret = pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx)  # Low contemp corr (mandatory)
    sp500_ret = pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx)

    # Copper returns driven by lagged SMH (+2w), lagged EWY (+1w), lagged HYG (+1w), plus CAT co-movement
    target_ret = (
        0.55 * smh_ret.shift(2).fillna(0.0)
        + 0.45 * ewy_ret.shift(1).fillna(0.0)
        + 0.40 * hyg_ret.shift(1).fillna(0.0)
        + 0.60 * cat_ret
        + pd.Series(rng.normal(0.0, 0.01, size=len(idx)), index=idx)
    )

    # 3 collinear major miners + 1 gold miner (must cap major=2, exclude gold=0)
    miner1 = target_ret * 0.75 + pd.Series(rng.normal(0.0, 0.01, size=len(idx)), index=idx)
    miner2 = target_ret * 0.65 + pd.Series(rng.normal(0.0, 0.018, size=len(idx)), index=idx)
    miner3 = target_ret * 0.62 + pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx)
    gold_miner = target_ret * 0.55 + pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx)

    universe = _make_universe([
        ("DX-Y.NYB", "macro_currency"),
        ("CL=F", "commodity_energy"),
        ("SMH", "tech_semi"),
        ("EWY", "em_asia"),
        ("HYG", "credit_hy"),
        ("CAT", "industrial_equipment"),
        ("FCX", "miner_major"),
        ("SCCO", "miner_major"),
        ("BHP", "miner_major"),
        ("ARIS", "miner_gold"),
    ])

    analysis = AnalysisConfig(
        window_mode="fixed",
        is_start=date(2021, 1, 1),
        is_end=date(2024, 10, 31),
        oos_start=date(2024, 11, 1),
        oos_end=date(2025, 12, 31),
        max_candidate_pairwise_corr=0.78,
        controls=["^GSPC"],
    )
    scr = FeatureScreener(ScreenerConfig(analysis=analysis), universe)
    series_map = {
        "HG=F": target_ret,
        "DX-Y.NYB": dxy_ret,
        "CL=F": clf_ret,
        "^GSPC": sp500_ret,
        "SMH": smh_ret,
        "EWY": ewy_ret,
        "HYG": hyg_ret,
        "CAT": cat_ret,
        "FCX": miner1,
        "SCCO": miner2,
        "BHP": miner3,
        "ARIS": gold_miner,
    }
    scr.prices = {t: pd.DataFrame({"returns": s}) for t, s in series_map.items()}

    scr.run_evaluation()
    scr.build_output()
    selected = scr._generate_selected_symbols()

    assert selected["selection_rules_version"] == "5.0.0"
    selected_by_ticker = {item["ticker"]: item for item in selected["selected"]}

    # Predictive leading indicators with low contemporaneous lag=0 correlation pass via predictive_lead track!
    assert "SMH" in selected_by_ticker
    assert selected_by_ticker["SMH"]["selection_track"] == "predictive_lead"
    assert selected_by_ticker["SMH"]["predictive_lead_lag"] == 2
    assert selected_by_ticker["SMH"]["predictive_sign_consistent"] is True

    assert "EWY" in selected_by_ticker
    assert "HYG" in selected_by_ticker
    assert "CAT" in selected_by_ticker

    # Mandatory CL=F receives full OOS evaluation even with weak IS corr
    assert "CL=F" in selected_by_ticker
    assert selected_by_ticker["CL=F"]["oos_n_obs"] is not None

    # Gold miners excluded (limit=0) and major miners capped at <= 2 (and pruned by 0.78 pairwise corr)
    assert "ARIS" not in selected_by_ticker
    major_count = sum(1 for item in selected["selected"] if item["category"] == "miner_major")
    assert major_count <= 2


def test_mandatory_null_oos_pearson_maps_to_unknown_sign_and_seed_universe_updated() -> None:
    idx = pd.date_range("2021-01-01", periods=230, freq="W-FRI")
    target_ret = pd.Series(np.sin(np.linspace(0, 20, len(idx))) * 0.02, index=idx)
    clf_ret = pd.Series(np.cos(np.linspace(0, 15, len(idx))) * 0.02, index=idx)

    # Very short OOS overlap (< 20) causes pairwise_oos.valid=False so oos_pearson stays None
    ev = Evaluator(
        target_returns=target_ret,
        is_start=date(2021, 1, 1),
        is_end=date(2024, 12, 31),
        oos_start=date(2025, 1, 1),
        oos_end=date(2025, 3, 15),
        min_oos_obs=40,
        mandatory_tickers={"CL=F"},
        enable_partial_corr=False,
    )
    res = ev.evaluate(clf_ret.iloc[:220], "CL=F", "commodity_energy")
    assert res.passed_is_retention is True
    assert res.oos_metrics is not None
    assert res.oos_metrics.pearson is None

    # Check seed file additions and miner_gold reclassification
    rows: dict[str, str] = {}
    with (BACKEND_ROOT / "config" / "seeds" / "broad_universe.csv").open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("ticker,"):
                continue
            parts = next(csv.reader([stripped]))
            rows[parts[0]] = parts[1]

    assert rows["SMH"] == "tech_semi"
    assert rows["EWY"] == "em_asia"
    assert rows["AUDUSD=X"] == "macro_currency"
    assert rows["CLP=X"] == "macro_currency"
    assert rows["^TNX"] == "rates_proxy"
    assert rows["ARIS"] == "miner_gold"
    assert rows["EDV.TO"] == "miner_gold"
