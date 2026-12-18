-- Migration 006: Root-cause Supabase PostgreSQL security hardening.
--
-- CopperMind accesses Supabase PostgreSQL exclusively through the FastAPI / arq
-- backend (using the `postgres` / `service_role` connection). Neither the
-- frontend nor any external client uses Supabase Auth or the PostgREST Data API
-- (`anon` / `authenticated` roles).
--
-- This migration resolves Supabase Security Advisor errors/warnings permanently:
--   1. Enables RLS on `public.long_term_outlook_snapshots` and every other table
--      in `public` (fixes 0013 `rls_disabled_in_public`).
--   2. Locks down `public.refresh_daily_sentiments` with an immutable empty
--      `search_path` and schema-qualified identifiers (fixes 0011
--      `function_search_path_mutable`) and revokes public/anon/authenticated execute.
--   3. Revokes PostgREST (`anon` / `authenticated`) grants on all existing tables,
--      sequences, and functions in `public`.
--   4. Alters `DEFAULT PRIVILEGES` for role `postgres` in schema `public` so
--      future tables/sequences/functions created via SQLAlchemy or migrations
--      never automatically inherit `anon` / `authenticated` grants.

-- 1. Enable RLS on all tables in schema `public` (idempotent).
DO $$
DECLARE
    tbl RECORD;
BEGIN
    FOR tbl IN
        SELECT schemaname, tablename
        FROM pg_tables
        WHERE schemaname = 'public'
          AND NOT rowsecurity
    LOOP
        EXECUTE format(
            'ALTER TABLE %I.%I ENABLE ROW LEVEL SECURITY',
            tbl.schemaname,
            tbl.tablename
        );
    END LOOP;
END $$;

-- 2. Harden `public.refresh_daily_sentiments` with immutable search_path (if present).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM pg_proc p
        JOIN pg_namespace n ON n.oid = p.pronamespace
        WHERE n.nspname = 'public'
          AND p.proname = 'refresh_daily_sentiments'
          AND pg_get_function_identity_arguments(p.oid) = 'p_from timestamp with time zone, p_to timestamp with time zone'
    ) THEN
        EXECUTE $fn$
            CREATE OR REPLACE FUNCTION public.refresh_daily_sentiments(
                p_from timestamp with time zone,
                p_to timestamp with time zone
            )
            RETURNS void
            LANGUAGE sql
            SET search_path = ''
            AS $body$
                INSERT INTO public.daily_sentiments(
                    date,
                    sentiment_index,
                    news_count,
                    avg_positive,
                    avg_neutral,
                    avg_negative,
                    weighting_method,
                    aggregated_at
                )
                SELECT
                    day AS date,
                    avg(score) AS sentiment_index,
                    count(*)::int AS news_count,
                    avg(prob_positive) AS avg_positive,
                    avg(prob_neutral) AS avg_neutral,
                    avg(prob_negative) AS avg_negative,
                    'simple_avg'::varchar AS weighting_method,
                    now() AS aggregated_at
                FROM (
                    SELECT
                        date_trunc('day', a.published_at) AS day,
                        s.score,
                        s.prob_positive,
                        s.prob_neutral,
                        s.prob_negative
                    FROM public.news_sentiments s
                    JOIN public.news_articles a ON a.id = s.news_article_id
                    WHERE a.published_at >= p_from
                      AND a.published_at < p_to
                ) x
                GROUP BY day
                ON CONFLICT (date) DO UPDATE
                SET
                    sentiment_index = EXCLUDED.sentiment_index,
                    news_count = EXCLUDED.news_count,
                    avg_positive = EXCLUDED.avg_positive,
                    avg_neutral = EXCLUDED.avg_neutral,
                    avg_negative = EXCLUDED.avg_negative,
                    weighting_method = EXCLUDED.weighting_method,
                    aggregated_at = EXCLUDED.aggregated_at;
            $body$;
        $fn$;

        REVOKE ALL ON FUNCTION public.refresh_daily_sentiments(
            timestamp with time zone,
            timestamp with time zone
        ) FROM PUBLIC;
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
            REVOKE ALL ON FUNCTION public.refresh_daily_sentiments(
                timestamp with time zone,
                timestamp with time zone
            ) FROM anon;
        END IF;
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
            REVOKE ALL ON FUNCTION public.refresh_daily_sentiments(
                timestamp with time zone,
                timestamp with time zone
            ) FROM authenticated;
        END IF;
    END IF;
END $$;

-- 3. Revoke anon/authenticated grants on all existing public objects + lock default privileges.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon;
        REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM anon;
        REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM anon;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON TABLES FROM anon;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON SEQUENCES FROM anon;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON FUNCTIONS FROM anon;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON ALL TABLES IN SCHEMA public FROM authenticated;
        REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM authenticated;
        REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM authenticated;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON TABLES FROM authenticated;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON SEQUENCES FROM authenticated;
        ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
            REVOKE ALL ON FUNCTIONS FROM authenticated;
    END IF;

    ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
        REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
END $$;
