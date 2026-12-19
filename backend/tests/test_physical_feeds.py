"""Offline unit tests for free physical & positioning feeds (Westmetall LME, CFTC COT, FRED JSON)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from deep_learning.data.physical_feeds import (
    parse_cftc_cot_json,
    parse_westmetall_lme_html,
)
from long_term.features import fetch_fred_macro_frames


def test_parse_westmetall_lme_html_extracts_spread_and_stocks():
    html = """
    <table>
      <tr><th>date</th><th>LME Copper Cash-Settlement</th><th>LME Copper 3-month</th><th>LME Copper stock</th></tr>
      <tr><td>26. November 2026</td><td>11,965.00</td><td>11,960.00</td><td>337,925</td></tr>
      <tr><td>25. November 2026</td><td>11,703.00</td><td>11,758.00</td><td>336,750</td></tr>
      <tr><td>22. November 2026</td><td>11,800.00</td><td>11,810.00</td><td>335,000</td></tr>
      <tr><td>20. November 2026</td><td>-</td><td>-</td><td>-</td></tr>
    </table>
    """
    df = parse_westmetall_lme_html(html)
    # Sunday 2026-11-22 and dash row must be excluded
    assert list(df.index.strftime("%Y-%m-%d")) == ["2026-11-25", "2026-11-26"]
    assert df.loc["2026-11-26", "lme_stock_tonnes"] == pytest.approx(337925.0)
    # Cash > 3M -> positive backwardation
    assert df.loc["2026-11-26", "lme_cash_3m_spread_pct"] > 0.0
    # Cash < 3M -> negative contango
    assert df.loc["2026-11-25", "lme_cash_3m_spread_pct"] < 0.0


def test_parse_cftc_cot_json_computes_net_pct_oi():
    records = [
        {
            "report_date_as_yyyy_mm_dd": "2026-11-10T00:00:00.000",
            "open_interest_all": "200000",
            "m_money_positions_long_all": "60000",
            "m_money_positions_short_all": "40000",
            "prod_merc_positions_long_all": "50000",
            "prod_merc_positions_short_all": "90000",
        },
        {
            "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
            "open_interest_all": "250000",
            "m_money_positions_long_all": "50000",
            "m_money_positions_short_all": "75000",
            "prod_merc_positions_long_all": "80000",
            "prod_merc_positions_short_all": "60000",
        },
    ]
    df = parse_cftc_cot_json(records)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2026-11-10", "2026-11-17"]
    assert df.loc["2026-11-10", "cot_mm_net_pct_oi"] == pytest.approx(0.10)
    assert df.loc["2026-11-10", "cot_prod_net_pct_oi"] == pytest.approx(-0.20)
    assert df.loc["2026-11-17", "cot_mm_net_pct_oi"] == pytest.approx(-0.10)
    assert np.isfinite(df.loc["2026-11-17", "cot_mm_net"])


def test_fetch_fred_macro_frames_prefers_json_api_when_key_set(monkeypatch):
    import requests

    calls: list[tuple[str, dict]] = []

    def fake_get(url, params=None, **_kwargs):
        calls.append((url, dict(params or {})))
        if "api.stlouisfed.org" in url:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "observations": [
                        {"date": "2026-11-20", "value": "4.20"},
                        {"date": "2026-11-21", "value": "."},
                        {"date": "2026-11-22", "value": "4.25"},
                    ]
                },
            )
        return SimpleNamespace(status_code=200, text="DATE,DGS10\n2026-11-20,4.10\n")

    monkeypatch.setattr(requests, "get", fake_get)

    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    frames_json = fetch_fred_macro_frames(("DGS10",))
    assert "DGS10" in frames_json
    assert len(frames_json["DGS10"]) == 2
    assert "api.stlouisfed.org" in calls[0][0]
    assert calls[0][1]["api_key"] == "test-fred-key"

    calls.clear()
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    import app.settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "get_settings",
        lambda: SimpleNamespace(fred_api_key=None),
    )
    frames_csv = fetch_fred_macro_frames(("DGS10",))
    assert "DGS10" in frames_csv
    assert "fredgraph.csv" in calls[0][0]


def test_lme_warehouse_db_upsert_load_idempotency():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import LMEWarehouseData
    from deep_learning.data.physical_feeds import (
        load_lme_warehouse_from_db,
        upsert_lme_warehouse_to_db,
    )

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    LMEWarehouseData.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        idx = pd.to_datetime(["2025-05-05", "2025-05-06", "2025-05-10"])  # includes Saturday
        df1 = pd.DataFrame(
            {
                "lme_cash_usd_t": [9500.0, 9550.0, 9600.0],
                "lme_3m_usd_t": [9450.0, 9500.0, 9550.0],
                "lme_stock_tonnes": [120000.0, 119500.0, 119000.0],
                "lme_cash_3m_spread_pct": [0.005291, 0.005263, 0.005236],
            },
            index=idx,
        )
        with Session() as s:
            assert upsert_lme_warehouse_to_db(s, df1, commit=True) == 2  # Saturday skipped
            loaded = load_lme_warehouse_from_db(s, start_year=2025)
            assert len(loaded) == 2
            assert loaded.loc["2025-05-05", "lme_stock_tonnes"] == pytest.approx(120000.0)

            # Re-upsert overlapping date updates value without duplicating rows.
            df2 = pd.DataFrame(
                {
                    "lme_cash_usd_t": [9600.0],
                    "lme_3m_usd_t": [9500.0],
                    "lme_stock_tonnes": [118000.0],
                    "lme_cash_3m_spread_pct": [float("nan")],  # recomputed from cash & 3M
                },
                index=pd.to_datetime(["2025-05-06"]),
            )
            assert upsert_lme_warehouse_to_db(s, df2, commit=True) == 1
            reloaded = load_lme_warehouse_from_db(s, start_year=2025)
            assert len(reloaded) == 2
            assert reloaded.loc["2025-05-06", "lme_stock_tonnes"] == pytest.approx(118000.0)
            assert reloaded.loc["2025-05-06", "lme_cash_3m_spread_pct"] == pytest.approx(
                (9600.0 - 9500.0) / 9500.0
            )
    finally:
        engine.dispose()


def test_fetch_westmetall_skips_complete_db_years_persists_new_and_falls_back(
    monkeypatch, tmp_path
):
    import requests
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import LMEWarehouseData
    from deep_learning.data.physical_feeds import (
        fetch_westmetall_lme_copper,
        load_lme_warehouse_from_db,
        upsert_lme_warehouse_to_db,
    )

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    LMEWarehouseData.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        # Seed 2024 as a complete year (>= 200 valid weekday rows in DB).
        bdays_2024 = pd.bdate_range("2024-01-02", periods=220)
        seed_df = pd.DataFrame(
            {
                "lme_cash_usd_t": np.full(len(bdays_2024), 9100.0),
                "lme_3m_usd_t": np.full(len(bdays_2024), 9200.0),
                "lme_stock_tonnes": np.full(len(bdays_2024), 150000.0),
                "lme_cash_3m_spread_pct": np.full(len(bdays_2024), -0.01087),
            },
            index=bdays_2024,
        )
        scraped_years: list[int] = []

        def fake_get(_url, params=None, **_kw):
            yr = int((params or {}).get("year", 0))
            scraped_years.append(yr)
            html = (
                "<table>"
                f"<tr><td>05.05.{yr}</td><td>9,400.00</td><td>9,350.00</td><td>110,000</td></tr>"
                "</table>"
            )
            return SimpleNamespace(status_code=200, text=html)

        monkeypatch.setattr(requests, "get", fake_get)

        with Session() as s:
            upsert_lme_warehouse_to_db(s, seed_df, commit=True)
            df = fetch_westmetall_lme_copper(
                start_year=2024,
                end_year=2025,
                cache_dir=tmp_path,
                session=s,
                persist_to_db=True,
            )
            assert 2024 not in scraped_years
            assert 2025 in scraped_years
            assert len(df) == 221
            persisted = load_lme_warehouse_from_db(s, start_year=2024)
            assert len(persisted) == 221
            assert persisted.loc["2025-05-05", "lme_stock_tonnes"] == pytest.approx(110000.0)

            # Fail-open to DB rows when HTTP raises ConnectionError.
            def fail_get(*_args, **_kw):
                raise requests.ConnectionError("network down")

            monkeypatch.setattr(requests, "get", fail_get)
            fallback_df = fetch_westmetall_lme_copper(
                start_year=2024,
                end_year=2026,
                cache_dir=tmp_path / "empty_cache",
                session=s,
                persist_to_db=True,
            )
            assert len(fallback_df) == 221
    finally:
        engine.dispose()


def test_ensure_lme_warehouse_schema_migrates_legacy_table():
    from sqlalchemy import create_engine, inspect, text
    from app.db import _ensure_lme_warehouse_schema

    engine = create_engine("sqlite://")
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE lme_warehouse_data ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "date DATETIME NOT NULL UNIQUE, "
                    "total_stock_tonnes FLOAT NOT NULL, "
                    "cancelled_warrants_tonnes FLOAT, "
                    "on_warrant_tonnes FLOAT, "
                    "cancelled_ratio FLOAT, "
                    "fetched_at DATETIME NOT NULL)"
                )
            )
            _ensure_lme_warehouse_schema(conn, is_sqlite=True)
            col_names = {c["name"] for c in inspect(conn).get_columns("lme_warehouse_data")}
            assert {"cash_usd_t", "three_month_usd_t", "cash_3m_spread_pct"}.issubset(col_names)
    finally:
        engine.dispose()


def test_lme_upsert_zero_write_idempotency_and_delta_spy(monkeypatch, tmp_path):
    import requests
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import LMEWarehouseData
    from deep_learning.data import physical_feeds as pf

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    LMEWarehouseData.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        idx = pd.to_datetime(["2026-05-04", "2026-05-05"])
        df = pd.DataFrame(
            {
                "lme_cash_usd_t": [9500.0, 9550.0],
                "lme_3m_usd_t": [9450.0, 9500.0],
                "lme_stock_tonnes": [120000.0, 119500.0],
                "lme_cash_3m_spread_pct": [
                    (9500.0 - 9450.0) / 9450.0,
                    (9550.0 - 9500.0) / 9500.0,
                ],
            },
            index=idx,
        )
        with Session() as s:
            assert pf.upsert_lme_warehouse_to_db(s, df, commit=True) == 2
            # Re-upserting identical rows must trigger 0 writes via IS DISTINCT FROM.
            assert pf.upsert_lme_warehouse_to_db(s, df, commit=True) == 0

            # Spy on upsert calls through fetch_westmetall_lme_copper.
            orig_upsert = pf.upsert_lme_warehouse_to_db
            spy_rows: list[int] = []

            def spy_upsert(session_arg, frame_arg, **kwargs):
                spy_rows.append(len(frame_arg))
                return orig_upsert(session_arg, frame_arg, **kwargs)

            monkeypatch.setattr(pf, "upsert_lme_warehouse_to_db", spy_upsert)

            html_same = (
                "<table>"
                "<tr><td>04.05.2026</td><td>9,500.00</td><td>9,450.00</td><td>120,000</td></tr>"
                "<tr><td>05.05.2026</td><td>9,550.00</td><td>9,500.00</td><td>119,500</td></tr>"
                "</table>"
            )
            monkeypatch.setattr(
                requests, "get", lambda *_a, **_kw: SimpleNamespace(status_code=200, text=html_same)
            )
            pf.fetch_westmetall_lme_copper(
                start_year=2026, end_year=2026, cache_dir=tmp_path, session=s, persist_to_db=True
            )
            assert spy_rows == []

            html_plus_one = (
                "<table>"
                "<tr><td>04.05.2026</td><td>9,500.00</td><td>9,450.00</td><td>120,000</td></tr>"
                "<tr><td>05.05.2026</td><td>9,550.00</td><td>9,500.00</td><td>119,500</td></tr>"
                "<tr><td>06.05.2026</td><td>9,600.00</td><td>9,540.00</td><td>119,000</td></tr>"
                "</table>"
            )
            monkeypatch.setattr(
                requests, "get", lambda *_a, **_kw: SimpleNamespace(status_code=200, text=html_plus_one)
            )
            out = pf.fetch_westmetall_lme_copper(
                start_year=2026, end_year=2026, cache_dir=tmp_path, session=s, persist_to_db=True
            )
            assert spy_rows == [1]
            assert len(out) == 3
    finally:
        engine.dispose()


def test_load_lme_warehouse_respects_end_year_bound():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import LMEWarehouseData
    from deep_learning.data.physical_feeds import (
        load_lme_warehouse_from_db,
        upsert_lme_warehouse_to_db,
    )

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    LMEWarehouseData.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        idx = pd.to_datetime(["2024-12-31", "2025-01-02"])
        df = pd.DataFrame(
            {
                "lme_cash_usd_t": [9000.0, 9100.0],
                "lme_3m_usd_t": [9050.0, 9150.0],
                "lme_stock_tonnes": [270000.0, 269000.0],
                "lme_cash_3m_spread_pct": [-0.005525, -0.005464],
            },
            index=idx,
        )
        with Session() as s:
            upsert_lme_warehouse_to_db(s, df, commit=True)
            only_2024 = load_lme_warehouse_from_db(s, start_year=2024, end_year=2024)
            assert list(only_2024.index.strftime("%Y-%m-%d")) == ["2024-12-31"]
    finally:
        engine.dispose()


def test_db_migration_helpers_reject_sql_injection():
    from sqlalchemy import create_engine
    from app.db import _ensure_columns, _sqlite_columns

    engine = create_engine("sqlite://")
    try:
        with engine.begin() as conn:
            with pytest.raises(ValueError, match="Invalid SQL table name"):
                _sqlite_columns(conn, "lme_warehouse_data; DROP TABLE price_bars")
            with pytest.raises(ValueError, match="Invalid SQL table name"):
                _ensure_columns(
                    conn,
                    "lme_warehouse_data; DROP TABLE price_bars",
                    [("ok_col", "FLOAT", "FLOAT")],
                    is_sqlite=True,
                )
            conn.execute(
                __import__("sqlalchemy").text(
                    "CREATE TABLE safe_tbl (id INTEGER PRIMARY KEY)"
                )
            )
            with pytest.raises(ValueError, match="Invalid SQL column name"):
                _ensure_columns(
                    conn, "safe_tbl", [("col; --", "FLOAT", "FLOAT")], is_sqlite=True
                )
            with pytest.raises(ValueError, match="Invalid SQL column type"):
                _ensure_columns(
                    conn,
                    "safe_tbl",
                    [("new_col", "FLOAT; DROP TABLE x", "FLOAT; DROP TABLE x")],
                    is_sqlite=True,
                )
    finally:
        engine.dispose()


def test_lme_upsert_savepoint_preserves_outer_transaction_on_error(monkeypatch):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import LMEWarehouseData
    from deep_learning.data.physical_feeds import (
        load_lme_warehouse_from_db,
        upsert_lme_warehouse_to_db,
    )

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    LMEWarehouseData.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        with Session() as s:
            s.add(
                LMEWarehouseData(
                    date=datetime(2026, 5, 4, tzinfo=timezone.utc),
                    total_stock_tonnes=120000.0,
                    cash_usd_t=9500.0,
                    three_month_usd_t=9450.0,
                    cash_3m_spread_pct=(9500.0 - 9450.0) / 9450.0,
                    fetched_at=datetime.now(timezone.utc),
                )
            )
            s.flush()

            orig_exec = s.execute

            def failing_exec(stmt, *args, **kwargs):
                if "INSERT INTO lme_warehouse_data" in str(stmt):
                    raise RuntimeError("simulated upsert failure")
                return orig_exec(stmt, *args, **kwargs)

            monkeypatch.setattr(s, "execute", failing_exec)
            bad_df = pd.DataFrame(
                {
                    "lme_cash_usd_t": [9600.0],
                    "lme_3m_usd_t": [9550.0],
                    "lme_stock_tonnes": [119000.0],
                    "lme_cash_3m_spread_pct": [(9600.0 - 9550.0) / 9550.0],
                },
                index=pd.to_datetime(["2026-05-05"]),
            )
            assert upsert_lme_warehouse_to_db(s, bad_df, commit=False) == 0
            monkeypatch.setattr(s, "execute", orig_exec)
            s.commit()

        with Session() as s_check:
            loaded = load_lme_warehouse_from_db(s_check, start_year=2026)
            assert list(loaded.index.strftime("%Y-%m-%d")) == ["2026-05-04"]
    finally:
        engine.dispose()


def test_fetch_oecd_cli_frames_parses_usa_and_chn_and_overrides_stale_fred(monkeypatch):
    import requests

    calls: list[str] = []
    oecd_csv = (
        "REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        "USA,2026-10,100.85\n"
        "USA,2026-11,100.94\n"
        "CHN,2026-10,96.71\n"
        "CHN,2026-11,96.49\n"
    )

    def fake_get(url, **_kw):
        calls.append(url)
        if "sdmx.oecd.org" in url:
            return SimpleNamespace(status_code=200, text=oecd_csv)
        raise AssertionError(f"Unexpected non-OECD call: {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    frames = fetch_fred_macro_frames(("USALOLITONOSTSAM", "CHNLOLITONOSTSAM"))
    assert len(calls) == 1
    assert "sdmx.oecd.org" in calls[0]
    assert set(frames.keys()) == {"USALOLITONOSTSAM", "CHNLOLITONOSTSAM"}
    assert list(frames["USALOLITONOSTSAM"].columns) == ["date", "value"]
    assert frames["USALOLITONOSTSAM"]["value"].iloc[-1] == pytest.approx(100.94)
    assert frames["CHNLOLITONOSTSAM"]["value"].iloc[-1] == pytest.approx(96.49)


def test_fetch_fred_macro_frames_falls_back_to_fred_when_oecd_fails(monkeypatch):
    import requests
    import app.settings as app_settings

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(
        app_settings, "get_settings", lambda: SimpleNamespace(fred_api_key=None)
    )
    calls: list[str] = []

    def fake_get(url, **_kw):
        calls.append(url)
        if "sdmx.oecd.org" in url:
            return SimpleNamespace(status_code=503, text="")
        return SimpleNamespace(
            status_code=200,
            text="DATE,USALOLITONOSTSAM\n2024-01-01,99.85\n",
        )

    monkeypatch.setattr(requests, "get", fake_get)
    frames = fetch_fred_macro_frames(("USALOLITONOSTSAM",))
    assert any("sdmx.oecd.org" in u for u in calls)
    assert any("fredgraph.csv" in u for u in calls)
    assert "USALOLITONOSTSAM" in frames
    assert frames["USALOLITONOSTSAM"]["value"].iloc[-1] == pytest.approx(99.85)



