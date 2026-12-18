"""Security regression tests for PostgreSQL RLS enforcement and Supabase migrations."""

from pathlib import Path
from unittest.mock import MagicMock

from app import long_term_models, models  # noqa: F401
from app.db import Base, _ensure_postgres_rls


def test_ensure_postgres_rls_skips_sqlite():
    conn = MagicMock()
    _ensure_postgres_rls(conn, is_sqlite=True)
    conn.execute.assert_not_called()


def test_ensure_postgres_rls_enables_rls_for_managed_tables_only():
    conn = MagicMock()
    select_result = MagicMock()
    select_result.fetchall.return_value = [
        ("long_term_outlook_snapshots",),
        ("price_bars",),
        ("unmanaged_external_table",),
    ]
    conn.execute.side_effect = [select_result, MagicMock(), MagicMock()]

    assert "long_term_outlook_snapshots" in Base.metadata.tables
    assert "price_bars" in Base.metadata.tables

    _ensure_postgres_rls(conn, is_sqlite=False)

    executed_sql = [str(call.args[0]) for call in conn.execute.call_args_list]
    assert len(executed_sql) == 3
    assert "FROM pg_tables" in executed_sql[0]
    assert (
        'ALTER TABLE public."long_term_outlook_snapshots" ENABLE ROW LEVEL SECURITY'
        in executed_sql[1]
    )
    assert 'ALTER TABLE public."price_bars" ENABLE ROW LEVEL SECURITY' in executed_sql[2]


def test_migration_006_hardens_rls_search_path_and_default_privileges():
    migration_path = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "006_supabase_security_hardening.sql"
    )
    sql = migration_path.read_text(encoding="utf-8")

    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "SET search_path = ''" in sql
    assert "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon" in sql
    assert "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM authenticated" in sql
    assert "ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public" in sql
