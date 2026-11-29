"""
Feature Screener orchestrator.

Coordinates price fetching, evaluation, scoring, and output generation.
"""

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from screener.core.config import ScreenerConfig, load_config, compute_config_hash
from screener.core.fingerprint import compute_fingerprint
from screener.core.run_context import RunContext, DATA_PROVIDER_NOTES, get_run_date

from screener.contracts.universe import UniverseOutput
from screener.contracts.screener import (
    ScreenerOutput,
    ScreenerMeta,
    TargetInfo,
    AnalysisParameters,
    ScreenerCandidate,
    PeriodMetrics as PeriodMetricsContract,
    CandidateDecision,
    ExcludedCandidate,
    ArtifactReference,
)

from screener.feature_screener.fetcher import PriceFetcher
from screener.feature_screener.evaluator import Evaluator, CandidateEvaluation

logger = logging.getLogger(__name__)


class FeatureScreener:
    """
    Main orchestrator for correlation screening.
    """
    
    def __init__(
        self,
        config: ScreenerConfig,
        universe: UniverseOutput
    ):
        """
        Initialize screener.
        
        Args:
            config: Screener configuration
            universe: Universe to screen
        """
        self.config = config
        self.universe = universe
        self.context = RunContext(prefix="scr")
        
        # Resolve active IS/OOS windows (rolling shifts automatically with run_date)
        run_date_obj = date.fromisoformat(get_run_date())
        (
            self.is_start,
            self.is_end,
            self.oos_start,
            self.oos_end,
        ) = self.config.analysis.resolve_windows(run_date_obj)
        
        # Initialize fetcher
        cache_dir = Path(config.artifact_base_dir) / "raw" / "prices"
        self.fetcher = PriceFetcher(config.fetcher, cache_dir)
        
        # Storage
        self.prices: dict[str, pd.DataFrame] = {}
        self.evaluations: list[CandidateEvaluation] = []
        self.output: Optional[ScreenerOutput] = None
    
    def fetch_prices(self) -> int:
        """
        Fetch prices for target and all universe symbols.
        
        Returns:
            Number of symbols successfully fetched
        """
        logger.info("Fetching prices...")
        
        # Get list of symbols to fetch
        symbols = [self.config.target]
        symbols.extend(self.universe.get_included_tickers())
        
        # Add control symbols
        for ctrl in self.config.analysis.controls:
            if ctrl not in symbols:
                symbols.append(ctrl)
        
        # Deduplicate
        symbols = list(dict.fromkeys(symbols))
        
        # Calculate date range
        start_date = str(self.is_start)
        end_date = str(self.oos_end)
        
        logger.info(f"Fetching {len(symbols)} symbols from {start_date} to {end_date}")
        
        def progress_callback(current, total, symbol):
            if current % 20 == 0 or current == total:
                logger.info(f"Fetch progress: {current}/{total} ({symbol})")
        
        self.prices = self.fetcher.fetch_batch(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            frequency=self.config.filter.frequency,
            progress_callback=progress_callback
        )

        if self.fetcher.cache is not None:
            try:
                self.fetcher.cache.clear(older_than_days=14)
            except Exception as exc:
                logger.debug("Stale screener price cache prune skipped: %s", exc)
        
        logger.info(f"Fetched {len(self.prices)} symbols successfully")
        
        return len(self.prices)
    
    def run_evaluation(self) -> int:
        """
        Run IS/OOS evaluation on all candidates.
        
        Returns:
            Number of candidates that passed IS retention
        """
        logger.info("Running evaluation...")
        
        # Check target exists
        target_ticker = self.config.target
        if target_ticker not in self.prices:
            raise ValueError(f"Target {target_ticker} not in fetched prices")
        
        target_df = self.prices[target_ticker]
        target_returns = target_df["returns"].dropna()
        
        # Prepare control series
        controls = {}
        for ctrl in self.config.analysis.controls:
            if ctrl in self.prices:
                controls[ctrl] = self.prices[ctrl]["returns"].dropna()
            else:
                logger.warning(f"Control {ctrl} not available")
        
        # Initialize evaluator
        evaluator = Evaluator(
            target_returns=target_returns,
            is_start=self.is_start,
            is_end=self.is_end,
            oos_start=self.oos_start,
            oos_end=self.oos_end,
            rolling_window=self.config.analysis.rolling_window_weeks,
            lead_lag_max=self.config.analysis.lead_lag_max_periods,
            sign_flip_epsilon=self.config.analysis.sign_flip_epsilon,
            min_is_corr_threshold=self.config.analysis.min_is_corr_threshold,
            min_obs=self.config.analysis.min_obs,
            min_oos_obs=self.config.analysis.min_oos_obs,
            controls=controls,
            enable_partial_corr=self.config.analysis.enable_partial_corr,
            min_is_predictive_corr=self.config.analysis.min_is_predictive_corr,
            mandatory_tickers={"DX-Y.NYB", "CL=F"},
        )
        
        # Prepare candidates (excluding target and controls)
        candidates = {}
        skip_tickers = {target_ticker} | set(self.config.analysis.controls)
        
        for symbol in self.universe.universe:
            if symbol.status != "included":
                continue
            
            ticker = symbol.canonical_ticker
            if ticker in skip_tickers:
                continue
            
            if ticker not in self.prices:
                continue
            
            returns = self.prices[ticker]["returns"].dropna()
            candidates[ticker] = (returns, symbol.category)
        
        logger.info(f"Evaluating {len(candidates)} candidates...")
        
        def progress_callback(current, total, ticker):
            if current % 25 == 0 or current == total:
                logger.info(f"Eval progress: {current}/{total} ({ticker})")
        
        self.evaluations = evaluator.evaluate_batch(
            candidates=candidates,
            progress_callback=progress_callback
        )
        
        passed = sum(1 for e in self.evaluations if e.passed_is_retention)
        logger.info(f"Evaluation complete: {passed}/{len(self.evaluations)} passed retention")
        
        return passed
    
    def _has_valid_oos(self, eval_result: CandidateEvaluation) -> bool:
        """Check if candidate has valid OOS data."""
        if eval_result.oos_metrics is None:
            return False
        if eval_result.oos_metrics.n_obs is None or eval_result.oos_metrics.n_obs < self.config.analysis.min_oos_obs:
            return False
        if eval_result.oos_metrics.pearson is None:
            return False
        return True
    
    def score_and_rank(self) -> list[CandidateEvaluation]:
        """
        Score and rank candidates.
        
        Returns:
            Sorted list of evaluations (best first)
        """
        # Filter to those that passed IS retention AND have valid OOS
        passed = [
            e for e in self.evaluations 
            if e.passed_is_retention and self._has_valid_oos(e)
        ]
        
        # Score each candidate
        for eval_result in passed:
            eval_result.composite_score = self._compute_score(eval_result)
        
        # Sort by score (descending)
        passed.sort(key=lambda x: getattr(x, 'composite_score', 0), reverse=True)
        
        # Assign ranks
        for rank, eval_result in enumerate(passed, start=1):
            eval_result.rank = rank
        
        return passed
    
    def _compute_score(self, eval_result: CandidateEvaluation) -> float:
        """
        Compute composite score rewarding strictly causal predictive leads,
        incremental signal beyond DXY/SP500 (`partial_corr`), and IS/OOS
        sign-consistent co-movement.
        """
        score = 0.0
        w_partial = float(self.config.analysis.partial_corr_weight)
        lead_bonus = float(self.config.analysis.lead_lag_bonus)

        is_p = eval_result.is_metrics.pearson
        oos_p = eval_result.oos_metrics.pearson if eval_result.oos_metrics else None
        is_lead_c = eval_result.is_metrics.predictive_lead_corr
        oos_lead_c = eval_result.oos_metrics.predictive_lead_corr if eval_result.oos_metrics else None
        lead_consistent = bool(
            eval_result.oos_metrics
            and eval_result.oos_metrics.predictive_sign_consistent
            and oos_lead_c is not None
        )

        # 1. Strictly causal predictive lead (weight 0.26; requires IS/OOS sign agreement)
        if lead_consistent and oos_lead_c is not None:
            score += abs(oos_lead_c) * 0.26
        elif eval_result.oos_metrics is None and is_lead_c is not None:
            score += abs(is_lead_c) * 0.10

        # 2. Incremental partial correlation beyond equity/USD controls (weight 0.24 default)
        if eval_result.oos_metrics and eval_result.oos_metrics.partial_corr is not None:
            score += abs(eval_result.oos_metrics.partial_corr) * w_partial
        elif eval_result.is_metrics.partial_corr is not None:
            score += abs(eval_result.is_metrics.partial_corr) * (w_partial * 0.5)

        # 3. Sign-consistent contemporaneous IS/OOS strength (weight 0.22; penalized on flip)
        if is_p is not None and oos_p is not None:
            if is_p * oos_p > 0:
                score += ((abs(is_p) + abs(oos_p)) * 0.5) * 0.22
            else:
                score += abs(oos_p) * 0.08
        elif oos_p is not None:
            score += abs(oos_p) * 0.18
        elif is_p is not None:
            score += abs(is_p) * 0.11

        # 4. Rolling stability (weight 0.16)
        if eval_result.is_metrics.rolling_corr_std is not None:
            stability = max(0.0, 1.0 - eval_result.is_metrics.rolling_corr_std / 0.3)
            score += stability * 0.16

        # 5. Sign consistency across rolling windows (weight 0.12)
        if eval_result.is_metrics.sign_flip_count is not None:
            consistency = max(0.0, 1.0 - eval_result.is_metrics.sign_flip_count / 5.0)
            score += consistency * 0.12

        # 6. Bonus for meaningful sign-consistent OOS predictive lead (|r| >= 0.18 at k >= 1)
        if lead_consistent and oos_lead_c is not None and abs(oos_lead_c) >= 0.18:
            score += lead_bonus

        return round(score, 4)

    def _is_pairwise_redundant(
        self,
        candidate_ticker: str,
        selected_tickers: list[str],
        threshold: float,
    ) -> bool:
        """Return True if candidate weekly returns correlate above *threshold* with any selected ticker."""
        if candidate_ticker not in self.prices or "returns" not in self.prices[candidate_ticker]:
            return False
        cand_ret = self.prices[candidate_ticker]["returns"].dropna()
        if len(cand_ret) < 20:
            return False
        for existing in selected_tickers:
            if existing not in self.prices or "returns" not in self.prices[existing]:
                continue
            other_ret = self.prices[existing]["returns"].dropna()
            aligned = pd.concat([cand_ret, other_ret], axis=1, join="inner").dropna()
            if len(aligned) < 20:
                continue
            corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            if pd.notna(corr) and abs(corr) >= threshold:
                return True
        return False
    
    def build_output(self) -> ScreenerOutput:
        """
        Build the final output contract.
        
        Returns:
            ScreenerOutput object
        """
        # Get ranked candidates
        ranked = self.score_and_rank()
        
        # Build candidate contracts
        candidates = []
        excluded = []
        
        for eval_result in self.evaluations:
            has_valid_oos = self._has_valid_oos(eval_result)
            
            if eval_result.passed_is_retention and has_valid_oos:
                # Passed both IS and OOS - include as candidate
                candidate = self._eval_to_candidate(eval_result, include_in_model=True)
                candidates.append(candidate)
            elif eval_result.passed_is_retention and not has_valid_oos:
                # Passed IS but no valid OOS data
                if eval_result.oos_metrics is None:
                    reason = "oos_missing_data"
                elif eval_result.oos_metrics.n_obs is None or eval_result.oos_metrics.n_obs < self.config.analysis.min_oos_obs:
                    reason = "oos_insufficient_observations"
                else:
                    reason = "oos_correlation_null"
                excluded.append(ExcludedCandidate(
                    ticker=eval_result.ticker,
                    reason=reason,
                    is_pearson=eval_result.is_metrics.pearson
                ))
            else:
                # Did not pass IS retention
                excluded.append(ExcludedCandidate(
                    ticker=eval_result.ticker,
                    reason=eval_result.error or "is_corr_below_threshold",
                    is_pearson=eval_result.is_metrics.pearson
                ))
        
        # Sort candidates by rank
        candidates.sort(key=lambda c: c.decision.rank or 999)
        
        # Build target info
        target_ticker = self.config.target
        target_df = self.prices.get(target_ticker)
        
        target_info = TargetInfo(
            ticker=target_ticker,
            first_date=str(target_df.index.min()) if target_df is not None else None,
            last_date=str(target_df.index.max()) if target_df is not None else None,
            total_weeks=len(target_df) if target_df is not None else None
        )
        
        # Build analysis parameters
        analysis_params = AnalysisParameters(
            is_start=str(self.is_start),
            is_end=str(self.is_end),
            oos_start=str(self.oos_start),
            oos_end=str(self.oos_end),
            rolling_window_weeks=self.config.analysis.rolling_window_weeks,
            lead_lag_max_periods=self.config.analysis.lead_lag_max_periods,
            sign_flip_epsilon=self.config.analysis.sign_flip_epsilon,
            min_is_corr_threshold=self.config.analysis.min_is_corr_threshold,
            min_obs=self.config.analysis.min_obs,
            controls=self.config.analysis.controls
        )
        
        # Build metadata
        config_hash = compute_config_hash(self.config)
        
        # Get universe fingerprint (prefer content_fingerprint if available)
        universe_fp = getattr(self.universe, 'content_fingerprint', None) or self.universe.fingerprint
        
        meta = ScreenerMeta(
            generated_at=self.context.generated_at,
            run_id=self.context.run_id,
            git_commit=self.context.git_commit,
            config_hash=config_hash,
            lib_versions=self.context.lib_versions,
            universe_version=self.universe.meta.run_id,
            universe_fingerprint=universe_fp
        )
        
        # Build content dict for DETERMINISTIC fingerprint (excludes meta)
        from screener.core.canonical import build_screener_content_dict
        
        content_dict = build_screener_content_dict(
            target=target_info.model_dump(),
            analysis_parameters=analysis_params.model_dump(),
            universe_content_fingerprint=universe_fp,
            candidates=[c.model_dump(by_alias=True) for c in candidates],
            excluded=[e.model_dump() for e in excluded]
        )
        content_fingerprint = compute_fingerprint(content_dict)
        
        # Build output dict for FULL fingerprint (includes meta)
        output_dict = {
            "meta": meta.model_dump(),
            "target": target_info.model_dump(),
            "analysis_parameters": analysis_params.model_dump(),
            "candidates": [c.model_dump(by_alias=True) for c in candidates],
            "excluded": [e.model_dump() for e in excluded]
        }
        output_fingerprint = compute_fingerprint(output_dict)
        
        self.output = ScreenerOutput(
            meta=meta,
            target=target_info,
            analysis_parameters=analysis_params,
            candidates=candidates,
            excluded=excluded,
            artifacts=[],
            content_fingerprint=content_fingerprint,
            output_fingerprint=output_fingerprint,
            fingerprint=content_fingerprint  # Deprecated, for backward compat
        )
        
        return self.output
    
    def _eval_to_candidate(
        self, 
        eval_result: CandidateEvaluation,
        include_in_model: bool = False
    ) -> ScreenerCandidate:
        """Convert CandidateEvaluation to ScreenerCandidate contract."""
        
        # Build IS metrics
        is_metrics = PeriodMetricsContract(
            pearson=eval_result.is_metrics.pearson,
            spearman=eval_result.is_metrics.spearman,
            rolling_corr_mean=eval_result.is_metrics.rolling_corr_mean,
            rolling_corr_std=eval_result.is_metrics.rolling_corr_std,
            sign_flip_count=eval_result.is_metrics.sign_flip_count,
            best_lead_lag=eval_result.is_metrics.best_lead_lag,
            best_lead_lag_corr=eval_result.is_metrics.best_lead_lag_corr,
            predictive_lead_lag=eval_result.is_metrics.predictive_lead_lag,
            predictive_lead_corr=eval_result.is_metrics.predictive_lead_corr,
            partial_corr=eval_result.is_metrics.partial_corr,
            passed_retention=eval_result.is_metrics.passed_retention,
            n_obs=eval_result.is_metrics.n_obs,
            first_date=eval_result.is_metrics.first_date,
            last_date=eval_result.is_metrics.last_date
        )
        
        # Build OOS metrics if available
        oos_metrics = None
        if eval_result.oos_metrics:
            oos_metrics = PeriodMetricsContract(
                pearson=eval_result.oos_metrics.pearson,
                spearman=eval_result.oos_metrics.spearman,
                rolling_corr_mean=eval_result.oos_metrics.rolling_corr_mean,
                rolling_corr_std=eval_result.oos_metrics.rolling_corr_std,
                sign_flip_count=eval_result.oos_metrics.sign_flip_count,
                frozen_lag=eval_result.oos_metrics.frozen_lag,
                lag_corr_at_frozen=eval_result.oos_metrics.lag_corr_at_frozen,
                predictive_lead_lag=eval_result.oos_metrics.predictive_lead_lag,
                predictive_lead_corr=eval_result.oos_metrics.predictive_lead_corr,
                predictive_sign_consistent=eval_result.oos_metrics.predictive_sign_consistent,
                partial_corr=eval_result.oos_metrics.partial_corr,
                n_obs=eval_result.oos_metrics.n_obs,
                first_date=eval_result.oos_metrics.first_date,
                last_date=eval_result.oos_metrics.last_date
            )
        
        # Build decision - include_in_model now passed as argument
        decision = CandidateDecision(
            rank=getattr(eval_result, 'rank', None),
            score_composite=getattr(eval_result, 'composite_score', None),
            include_in_model=include_in_model,
            notes=[]
        )
        
        return ScreenerCandidate(
            ticker=eval_result.ticker,
            category=eval_result.category,
            pairwise_obs=eval_result.pairwise_obs,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
            overrides_applied=[],
            decision=decision
        )
    
    def _generate_selected_symbols(self) -> dict:
        """
        Generate selected symbols with OOS quality gate + category limits.
        
        Pipeline order (critical):
        1. Apply OOS quality gate (global filter)
        2. Apply category limits (diversification)
        3. Export with full audit trail
        
        OOS Quality Gates (MVP):
        - min_oos_n_obs: 52 (weekly ~1 year)
        - min_oos_abs_pearson: 0.30 (abs allows negative correlations like VIX)
        - max_oos_rolling_std: 0.25 (stability requirement)
        
        Category Limits:
        - etf_copper: max 1, etf_miners: max 1, etf_metals: max 1
        - miner_major: max 4, miner_mid/junior/regional: max 2 each
        - other categories: max 2 each
        
        Tie-break: by composite score (already sorted by rank)
        
        Returns:
            Dict with selected symbols and full audit metadata
        """
        if self.output is None:
            return {"selected": [], "limits_applied": {}}
        
        # Selection rules version (increment when limits/logic changes)
        SELECTION_RULES_VERSION = "5.0.0"  # v5.0: dual-track predictive lead + orthogonal macro/demand whitelist

        # Global cap - hard limit on total selected
        MAX_SELECTED_TOTAL = 18

        min_oos_predictive_corr = float(getattr(self.config.analysis, "min_oos_predictive_corr", 0.14))

        # OOS Quality Gates (unified with Evaluator / AnalysisConfig)
        oos_quality_gates = {
            "min_oos_n_obs": int(self.config.analysis.min_oos_obs),
            "min_oos_abs_pearson": 0.28,  # structural peer floor (with IS/OOS sign agreement)
            "min_oos_predictive_corr": min_oos_predictive_corr,  # predictive leader floor (k >= 1)
            "max_oos_rolling_std": 0.25,  # stability requirement
            "max_target_corr": 0.95,      # exclude target copies (only at lag=0)
            "max_candidate_pairwise_corr": float(self.config.analysis.max_candidate_pairwise_corr),
        }

        # Category limits - orthogonal WHITELIST approach (default=0)
        # Eliminates copper miner cloning and unlocks genuine macro & industrial demand proxies.
        category_limits = {
            # Core copper & broad metals ETFs
            "etf_copper": 1,
            "etf_metals": 1,
            # Capped mining sector (avoid 11 collinear miner clones)
            "miner_major": 2,
            "miner_mid": 1,
            "miner_junior": 0,
            "miner_regional": 0,
            "miner_diversified": 0,
            "miner_gold": 0,
            # Macro, FX, Credit & Rates
            "macro_currency": 2,
            "macro_china": 1,
            "macro_em": 1,
            "em_asia": 1,
            "em_broad": 1,
            "em_commodity": 1,
            "credit_hy": 1,
            "rates_proxy": 1,
            "rates_inflation": 1,
            # Real economy & industrial copper demand proxies
            "tech_semi": 1,
            "tech_semi_equip": 1,
            "industrial_equipment": 1,
            "industrial_electrical": 1,
            "materials_steel": 1,
            "homebuilder": 1,
            # Commodities & Risk
            "commodity_base": 1,
            "commodity_energy": 1,
            "commodity_precious": 1,
            "index_vol": 1,
            # Default: 0 (whitelist only)
            "default": 0,
        }

        # Step 1: Apply dual-track OOS quality gate
        quality_passed: list[tuple[ScreenerCandidate, str]] = []
        excluded_reasons = {
            "oos_n_obs_too_low": 0,
            "oos_abs_pearson_too_low": 0,
            "oos_rolling_std_too_high": 0,
            "oos_target_redundant": 0,    # high corr + lag=0 = target copy
            "oos_metrics_missing": 0,
            "oos_pairwise_redundant": 0,
            "category_not_whitelisted": 0,
            "category_limit_reached": 0,
            "global_cap_reached": 0,
        }

        for candidate in self.output.candidates:
            oos = candidate.oos_metrics

            # Check for missing OOS metrics
            if oos is None:
                excluded_reasons["oos_metrics_missing"] += 1
                continue

            # Gate 1: Min OOS observations
            if oos.n_obs is None or oos.n_obs < oos_quality_gates["min_oos_n_obs"]:
                excluded_reasons["oos_n_obs_too_low"] += 1
                continue

            # Gate 2: Max OOS rolling std (stability)
            if oos.rolling_corr_std is not None and oos.rolling_corr_std > oos_quality_gates["max_oos_rolling_std"]:
                excluded_reasons["oos_rolling_std_too_high"] += 1
                continue

            # Gate 3: Target redundancy filter (only for contemporaneous, lag=0)
            frozen_lag = oos.frozen_lag if oos.frozen_lag is not None else candidate.is_metrics.best_lead_lag
            if frozen_lag == 0 and oos.pearson is not None and abs(oos.pearson) > oos_quality_gates["max_target_corr"]:
                excluded_reasons["oos_target_redundant"] += 1
                continue

            # Gate 4 (Dual-Track): Structural peer (sign-consistent Pearson >= 0.28) OR causal predictive lead (k >= 1)
            is_p = candidate.is_metrics.pearson if candidate.is_metrics else None
            oos_p = oos.pearson
            contemp_sign_ok = True if (is_p is None or oos_p is None) else (is_p * oos_p > 0)
            structural_ok = (
                oos_p is not None
                and abs(oos_p) >= oos_quality_gates["min_oos_abs_pearson"]
                and contemp_sign_ok
            )
            predictive_ok = bool(
                oos.predictive_sign_consistent is True
                and oos.predictive_lead_corr is not None
                and abs(oos.predictive_lead_corr) >= oos_quality_gates["min_oos_predictive_corr"]
            )

            if not (structural_ok or predictive_ok):
                excluded_reasons["oos_abs_pearson_too_low"] += 1
                continue

            track = "predictive_lead" if predictive_ok and not structural_ok else "structural_peer"
            quality_passed.append((candidate, track))

        def _sign_label(val: Optional[float]) -> str:
            if val is None:
                return "unknown"
            return "positive" if val >= 0 else "negative"

        def _build_entry(
            candidate: ScreenerCandidate,
            selection_source: str,
            selection_track: str,
        ) -> dict:
            is_m = candidate.is_metrics
            oos = candidate.oos_metrics
            return {
                "ticker": candidate.ticker,
                "category": candidate.category or "other",
                "selection_source": selection_source,
                "selection_track": selection_track,
                "rank": candidate.decision.rank if candidate.decision else None,
                "score_composite": candidate.decision.score_composite if candidate.decision else None,
                # IS metrics
                "is_pearson": is_m.pearson if is_m else None,
                "is_n_obs": is_m.n_obs if is_m else None,
                "is_best_lag": is_m.best_lead_lag if is_m else None,
                "predictive_lead_lag": (oos.predictive_lead_lag if oos else None) or (is_m.predictive_lead_lag if is_m else None),
                "is_predictive_lead_corr": is_m.predictive_lead_corr if is_m else None,
                # OOS metrics (full audit)
                "oos_pearson": oos.pearson if oos else None,
                "oos_pearson_sign": _sign_label(oos.pearson if oos else None),
                "oos_n_obs": oos.n_obs if oos else None,
                "oos_partial_corr": oos.partial_corr if oos else None,
                "oos_rolling_std": oos.rolling_corr_std if oos else None,
                "oos_frozen_lag": oos.frozen_lag if oos else None,
                "oos_lag_corr_at_frozen": oos.lag_corr_at_frozen if oos else None,
                "oos_predictive_lead_corr": oos.predictive_lead_corr if oos else None,
                "predictive_sign_consistent": oos.predictive_sign_consistent if oos else None,
            }

        # Step 2: Add MANDATORY core drivers first (always included)
        MANDATORY_SYMBOLS = ["DX-Y.NYB", "CL=F"]  # USD, Oil

        mandatory_added = []
        selected = []

        all_candidates_by_ticker = {c.ticker: c for c in self.output.candidates}
        all_evals_by_ticker = {e.ticker: e for e in self.evaluations}

        for ticker in MANDATORY_SYMBOLS:
            candidate = all_candidates_by_ticker.get(ticker)
            if candidate is None and ticker in all_evals_by_ticker:
                candidate = self._eval_to_candidate(
                    all_evals_by_ticker[ticker], include_in_model=True
                )
            if candidate is not None:
                selected.append(_build_entry(candidate, "mandatory", "mandatory"))
                mandatory_added.append(ticker)

        # Step 3: Apply category limits (whitelist) + global cap for screener-selected
        counts: dict[str, int] = {}

        for candidate, track in quality_passed:
            # Skip if already added as mandatory
            if candidate.ticker in mandatory_added:
                continue

            # Check global cap (accounting for mandatory already added)
            if len(selected) >= MAX_SELECTED_TOTAL:
                excluded_reasons["global_cap_reached"] += 1
                continue

            category = candidate.category or "other"
            limit = category_limits.get(category, category_limits["default"])

            # Whitelist check: default=0 means non-whitelisted categories are excluded
            if limit == 0:
                excluded_reasons["category_not_whitelisted"] += 1
                continue

            current = counts.get(category, 0)
            if current >= limit:
                excluded_reasons["category_limit_reached"] += 1
                continue

            selected_tickers = [item["ticker"] for item in selected]
            if self._is_pairwise_redundant(
                candidate.ticker,
                selected_tickers,
                oos_quality_gates["max_candidate_pairwise_corr"],
            ):
                excluded_reasons["oos_pairwise_redundant"] += 1
                continue

            selected.append(_build_entry(candidate, "screener", track))
            counts[category] = current + 1
        
        # Get universe fingerprint (prefer content_fingerprint)
        universe_fp = getattr(self.universe, 'content_fingerprint', None) or self.universe.fingerprint
        
        return {
            # Identifiers
            "run_id": self.context.run_id,
            "generated_at": self.context.generated_at,
            "screener_run_id": self.output.meta.run_id,
            # Fingerprints for audit trail
            "content_fingerprint": self.output.content_fingerprint,
            "output_fingerprint": self.output.output_fingerprint,
            "universe_content_fingerprint": universe_fp,
            # Selection metadata
            "selection_rules_version": SELECTION_RULES_VERSION,
            "target": self.config.target,
            # Candidate counts
            "total_candidates": len(self.output.candidates),
            "passed_oos_quality_gate": len(quality_passed),
            "mandatory_count": len(mandatory_added),
            "screener_selected_count": len(selected) - len(mandatory_added),
            "selected_count": len(selected),
            # Gate/limit configs
            "mandatory_symbols": MANDATORY_SYMBOLS,
            "mandatory_added": mandatory_added,
            "max_selected_total": MAX_SELECTED_TOTAL,
            "oos_quality_gates": oos_quality_gates,
            "category_limits": category_limits,
            "category_counts": counts,
            # Detailed exclusion reasons (all in one place)
            "excluded_reasons_summary": excluded_reasons,
            # Tie-break rule
            "tie_break_rule": "alphabetical_ticker_within_same_score",
            # Selected symbols with full audit data
            "selected": selected
        }
    
    def save(self, output_dir: str | Path) -> Path:
        """
        Save output to directory.
        
        Args:
            output_dir: Base output directory
            
        Returns:
            Path to screener_output.json file
        """
        if self.output is None:
            raise ValueError("Must call build_output() first")
        
        # Create run directory
        run_dir = Path(output_dir) / self.context.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save screener output
        output_path = run_dir / "screener_output.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.output.model_dump(by_alias=True), f, indent=2, default=str)
        
        # Save manifest
        manifest = {
            "run_id": self.context.run_id,
            "generated_at": self.context.generated_at,
            "universe_version": self.universe.meta.run_id,
            "artifacts": [
                {
                    "name": "screener_output.json",
                    "sha256": self.output.fingerprint
                }
            ],
            "fetch_stats": self.fetcher.get_stats()
        }
        
        manifest_path = run_dir / "run_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        
        # Generate selected_symbols.json with category limits
        selected = self._generate_selected_symbols()
        selected_path = run_dir / "selected_symbols.json"
        with open(selected_path, "w", encoding="utf-8") as f:
            json.dump(selected, f, indent=2)
        logger.info(f"Generated selected_symbols.json with {len(selected['selected'])} symbols")
        
        # Create 'latest' link
        latest_dir = Path(output_dir) / "latest"
        if latest_dir.exists():
            import shutil
            if latest_dir.is_symlink():
                latest_dir.unlink()
            elif latest_dir.is_dir():
                shutil.rmtree(latest_dir)
        
        try:
            latest_dir.symlink_to(run_dir.name, target_is_directory=True)
        except OSError:
            import shutil
            shutil.copytree(run_dir, latest_dir)
        
        logger.info(f"Saved results to {output_path}")
        
        return output_path


def load_universe(universe_path: str | Path) -> UniverseOutput:
    """Load universe from JSON file."""
    with open(universe_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return UniverseOutput(**data)


def run_screener(
    universe_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path = "artifacts/runs"
) -> ScreenerOutput:
    """
    Run full screening pipeline.
    
    Args:
        universe_path: Path to universe.json
        config_path: Path to YAML config
        output_dir: Output directory for results
        
    Returns:
        ScreenerOutput object
    """
    config = load_config(config_path)
    universe = load_universe(universe_path)
    
    screener = FeatureScreener(config, universe)
    screener.fetch_prices()
    screener.run_evaluation()
    output = screener.build_output()
    screener.save(output_dir)
    
    return output


def main(
    universe_path: str,
    config_path: str,
    overrides_path: Optional[str] = None,
    output_dir: str = "artifacts/runs"
):
    """
    CLI entry point for feature screener.
    
    Args:
        universe_path: Path to universe.json
        config_path: Path to YAML config
        overrides_path: Optional path to overrides.json
        output_dir: Output directory
    """
    import sys
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    try:
        output = run_screener(universe_path, config_path, output_dir)
        
        # Summary counts
        passed_final = len(output.candidates)
        excluded_total = len(output.excluded)
        
        # Count excluded reasons
        reason_counts = {}
        for e in output.excluded:
            reason_counts[e.reason] = reason_counts.get(e.reason, 0) + 1
        
        print(f"\n{'='*60}")
        print(f"Screening Complete")
        print(f"{'='*60}")
        print(f"Run ID:       {output.meta.run_id}")
        print(f"Universe:     {output.meta.universe_version}")
        print(f"Target:       {output.target.ticker}")
        print(f"Candidates:   {passed_final} passed / {excluded_total} excluded")
        print(f"Fingerprint:  {output.content_fingerprint[:30]}...")
        print(f"{'='*60}")
        
        # Exclusion breakdown
        if reason_counts:
            print(f"\nExcluded Reasons:")
            print(f"{'-'*40}")
            for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
                print(f"  {reason}: {count}")
        print(f"{'='*60}")
        
        # Top 10
        print(f"\nTop 10 Candidates:")
        print(f"{'-'*60}")
        print(f"{'Rank':<5} {'Ticker':<12} {'Category':<18} {'IS Corr':<10} {'OOS Corr':<10}")
        print(f"{'-'*60}")
        
        for c in output.get_top_candidates(10):
            oos_corr = c.oos_metrics.pearson if c.oos_metrics else None
            oos_str = f"{oos_corr:.3f}" if oos_corr is not None else "N/A"
            is_str = f"{c.is_metrics.pearson:.3f}" if c.is_metrics.pearson else "N/A"
            
            print(f"{c.decision.rank:<5} {c.ticker:<12} {(c.category or ''):<18} {is_str:<10} {oos_str:<10}")
        
        print(f"{'='*60}")
        
    except Exception as e:
        logger.error(f"Screening failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
