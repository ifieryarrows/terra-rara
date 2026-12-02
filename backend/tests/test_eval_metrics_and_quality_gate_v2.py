"""Tests for shared scientific evaluation metrics and 3-tier Quality Gate v2."""

from __future__ import annotations

import numpy as np
import pytest

from app.eval_metrics import (
    balanced_directional_accuracy,
    certainty_equivalent_return_bps,
    christoffersen_cc_test,
    clark_west_hac_test,
    crps_from_quantiles,
    crps_skill,
    cscv_pbo,
    deflated_sharpe_ratio,
    high_conviction_directional_accuracy,
    lins_concordance_correlation,
    magnitude_aware_hit_metrics,
    mincer_zarnowitz_diagnostics,
    newey_west_variance,
    pesaran_timmermann_test,
    scenario_active_metrics,
    vol_sized_portfolio_returns,
    winkler_interval_score,
    winkler_skill,
)
from app.quality_gate import (
    evaluate_long_term_quality_gate,
    evaluate_quality_gate_v2,
)

BASE_WEEKLY_METRICS = {
    "directional_accuracy": 0.54,
    "sharpe_ratio": 0.4,
    "variance_ratio": 0.95,
    "quantile_crossing_rate": 0.0,
    "median_sort_gap_max": 0.0,
    "weekly_directional_accuracy": 0.55,
    "weekly_magnitude_ratio": 0.45,
    "weekly_tail_capture_rate": 0.45,
    "weekly_pi80_coverage": 0.80,
    "weekly_pi80_width_ratio": 1.0,
    "weekly_pi96_coverage": 0.96,
    "weekly_pi96_width_ratio": 1.0,
    "weekly_quantile_crossing_rate": 0.0,
    "weekly_sorted_quantile_crossing_rate": 0.0,
    "weekly_median_sort_gap_max": 0.0,
    "weekly_sample_count": 120,
    "weekly_pred_positive_rate": 0.54,
    "weekly_actual_positive_rate": 0.55,
    "weekly_sharpe_ratio": 0.40,
    "weekly_sharpe_ratio_hac": 0.38,
    "weekly_mae_vs_naive_zero": 0.98,
    "weekly_raw_magnitude_ratio": 0.50,
    "weekly_median_bound_applied_rate": 0.05,
}


def test_eval_metrics_probabilistic_and_hac_primitives():
    rng = np.random.default_rng(7)
    n = 120
    y = rng.normal(0.01, 0.05, size=n)
    q_good = np.column_stack([y - 0.04, y - 0.02, y * 0.6, y + 0.02, y + 0.04])
    q_ref = np.repeat(np.quantile(y, [0.1, 0.25, 0.5, 0.75, 0.9])[None, :], n, axis=0)

    c_good = crps_from_quantiles(y, q_good)
    assert c_good > 0.0
    assert crps_skill(y, q_good, q_ref) > 0.20

    w_good = winkler_interval_score(y, q_good[:, 0], q_good[:, 4], alpha=0.20)
    assert w_good > 0.0
    assert winkler_skill(y, q_good[:, 0], q_good[:, 4], q_ref[:, 0], q_ref[:, 4], alpha=0.20) > 0.15

    assert newey_west_variance(y, nlags=4) > 0.0

    # True i.i.d. 80% Bernoulli hits -> CC p-value should not reject
    hits_ok = rng.binomial(1, 0.80, size=200)
    _, p_ok = christoffersen_cc_test(hits_ok, alpha=0.20)
    assert p_ok > 0.05

    # Heavily clustered under-coverage -> CC test rejects strongly
    hits_bad = np.array([0] * 40 + [1] * 40 + [0] * 40, dtype=int)
    _, p_bad = christoffersen_cc_test(hits_bad, alpha=0.20)
    assert p_bad < 0.01


def test_eval_metrics_econometric_utility_and_overfitting_guards():
    rng = np.random.default_rng(19)
    n = 160
    x = rng.normal(0.0, 0.05, size=n)
    y = 0.8 * x + rng.normal(0.0, 0.025, size=n)
    zero = np.zeros_like(y)

    cw_stat, cw_p = clark_west_hac_test(y, x, zero, nlags=3)
    assert cw_stat > 2.0
    assert cw_p < 0.01

    pt_stat, pt_p = pesaran_timmermann_test(y, x)
    assert pt_stat > 2.0
    assert pt_p < 0.01

    alpha, beta, r2 = mincer_zarnowitz_diagnostics(y, x)
    assert abs(alpha) < 0.02
    assert 0.5 < beta < 1.2
    assert r2 > 0.3

    assert balanced_directional_accuracy(y, x) > 0.75

    scale = np.full(n, 0.05)
    port_r = vol_sized_portfolio_returns(y, x, scale, cost_bps=5.0)
    dcer = certainty_equivalent_return_bps(port_r, annualisation=12.0, nlags=3)
    assert dcer > 50.0

    dsr = deflated_sharpe_ratio(1.5, port_r, n_trials=5, annualisation=12.0, effective_n=60)
    assert dsr > 0.80

    # Returns matrix for CSCV PBO
    mat = np.column_stack([port_r, port_r * 0.8 + rng.normal(0, 0.01, n), rng.normal(0, 0.02, n), rng.normal(0, 0.02, n)])
    pbo = cscv_pbo(mat, n_blocks=8)
    assert 0.0 <= pbo <= 1.0


def test_quality_gate_v2_three_tiers_and_legacy_fail_open():
    # Legacy dict without new v2 keys passes fail-open
    rep_legacy = evaluate_quality_gate_v2(BASE_WEEKLY_METRICS)
    assert rep_legacy.passed is True
    assert rep_legacy.tier_status == {
        "structural": "PASS",
        "probabilistic": "PASS",
        "econometric_utility": "PASS",
    }
    assert 0.0 <= rep_legacy.quality_score <= 100.0

    # Severe negative CRPS skill blocks Tier 2
    rep_bad_crps = evaluate_quality_gate_v2({**BASE_WEEKLY_METRICS, "weekly_crps_skill": -0.22})
    assert rep_bad_crps.passed is False
    assert rep_bad_crps.tier_status["probabilistic"] == "FAIL"
    assert any("WeeklyCRPSSkill=-0.2200" in r for r in rep_bad_crps.blocking_reasons)

    # Christoffersen severe clustering + out-of-band coverage blocks Tier 2
    rep_bad_cc = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_sample_count": 120,
            "weekly_pi80_coverage": 0.62,
            "weekly_cc_p": 0.0002,
        }
    )
    assert rep_bad_cc.passed is False
    assert rep_bad_cc.tier_status["probabilistic"] == "FAIL"
    assert any("WeeklyChristoffersenCC_p" in r for r in rep_bad_cc.blocking_reasons)

    # Slight negative CRPS skill and extreme MZ beta only produce non-blocking warnings
    rep_warn = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_crps_skill": -0.02,
            "weekly_mz_beta": 4.2,
            "weekly_pt_p": 0.45,
            "weekly_cw_p": 0.35,
            "weekly_delta_cer_bps": -15.0,
            "weekly_dsr": 0.10,
            "cscv_pbo": 0.60,
        }
    )
    assert rep_warn.passed is True
    assert any("WeeklyCRPSSkill" in w for w in rep_warn.warnings)
    assert any("WeeklyMZBeta" in w for w in rep_warn.warnings)
    assert any("CSCV_PBO" in w for w in rep_warn.warnings)


def test_long_term_quality_gate_anti_benchmaxxing_and_edge():
    good_lt = {
        "n_purged_oos_samples": 130,
        "directional_accuracy": 0.56,
        "mae_vs_naive_zero": 0.99,
        "pi80_coverage": 0.80,
        "sharpe_ratio": 0.25,
        "sized_sharpe_ratio": 0.32,
        "magnitude_ratio": 0.35,
        "quantile_crossing_rate": 0.0,
        "crps_skill": 0.025,
        "winkler_skill": 0.032,
        "cc_p_value": 0.18,
        "mz_beta": 0.85,
        "pt_p_value": 0.08,
        "cw_p_value": 0.09,
        "delta_cer_bps": 45.0,
        "dsr": 0.35,
    }
    rep_ok = evaluate_long_term_quality_gate(good_lt, "20D")
    assert rep_ok.passed is True
    assert rep_ok.quality_score > 60.0

    # Benchmaxxing collapse (MagRatio < 0.08) is explicitly blocked even with good MAE/DA
    rep_collapse = evaluate_long_term_quality_gate({**good_lt, "magnitude_ratio": 0.04}, "60D")
    assert rep_collapse.passed is False
    assert rep_collapse.tier_status["probabilistic"] == "FAIL"
    assert any("BenchmaxxingCollapse" in r for r in rep_collapse.blocking_reasons)

    # Worse than RW density (crps_skill < -0.04) is blocked
    rep_crps_fail = evaluate_long_term_quality_gate({**good_lt, "crps_skill": -0.08}, "60D")
    assert rep_crps_fail.passed is False
    assert any("CRPSSkill=-0.0800" in r for r in rep_crps_fail.blocking_reasons)

    # Zero/negative utility without combined CRPS+DA skill fails Tier 3
    rep_no_edge = evaluate_long_term_quality_gate(
        {**good_lt, "sharpe_ratio": -0.10, "sized_sharpe_ratio": -0.05, "delta_cer_bps": -10.0, "crps_skill": -0.01},
        "60D",
    )
    assert rep_no_edge.passed is False
    assert rep_no_edge.tier_status["econometric_utility"] == "FAIL"


def test_ccc_high_conviction_da_and_lt_gate_diagnostics():
    rng = np.random.default_rng(123)
    y = rng.normal(0.0, 0.08, size=100)
    pred_good = 0.65 * y + rng.normal(0.0, 0.02, size=100)
    pred_collapsed = 0.002 * np.sign(y)

    assert lins_concordance_correlation(y, pred_good) > 0.65
    assert lins_concordance_correlation(y, pred_collapsed) < 0.15
    assert high_conviction_directional_accuracy(y, pred_good, top_quantile=0.40) > 0.85

    rep = evaluate_long_term_quality_gate(
        {
            "n_purged_oos_samples": 100,
            "directional_accuracy": 0.56,
            "mae_vs_naive_zero": 0.96,
            "pi80_coverage": 0.82,
            "sharpe_ratio": 0.35,
            "sized_sharpe_ratio": 0.42,
            "magnitude_ratio": 0.16,
            "quantile_crossing_rate": 0.0,
            "crps_skill": 0.04,
            "ccc": -0.02,
            "high_conviction_da": 0.65,
        },
        "60D",
    )
    assert rep.passed is True
    assert rep.diagnostics["ccc"] == pytest.approx(-0.02)
    assert rep.diagnostics["high_conviction_da"] == pytest.approx(0.65)
    assert any("shrinkage/benchmaxxing risk" in w for w in rep.warnings)
    assert any("weak joint direction-magnitude concordance" in w for w in rep.warnings)


def test_magnitude_aware_hit_and_scenario_active_anti_benchmaxxing():
    y_log = np.log(1.0 + np.array([0.12, -0.10, 0.08, -0.09, 0.14, 0.11, -0.15, 0.09]))
    # Tiny benchmaxxer: 100% sign accuracy, but ~0.5% predictions on 8-15% moves
    p_tiny = 0.005 * np.sign(y_log)
    m_tiny = magnitude_aware_hit_metrics(y_log, p_tiny, "60D")
    assert m_tiny["real_hit_40"] == 0.0
    assert m_tiny["tiny_false_hit_rate"] == pytest.approx(1.0)

    # Strong realistic predictions: >= 50% of actual magnitude
    p_real = 0.55 * y_log
    m_real = magnitude_aware_hit_metrics(y_log, p_real, "60D")
    assert m_real["real_hit_40"] == pytest.approx(1.0)
    assert m_real["tiny_false_hit_rate"] == 0.0
    assert m_real["r2_zero"] > 0.70

    # Option-2 scenario metrics on active calls (realistic +/-8% Q25/Q75 band around +/-3% median -> ~7% Mid)
    p_mod = 0.03 * np.sign(y_log)
    q25 = p_mod - 0.08
    q75 = p_mod + 0.08
    cons = np.array([0.80, 0.85, 0.90, 0.40, 0.82, 0.88, 0.92, 0.50])
    scen = scenario_active_metrics(y_log, p_mod, q25, q75, cons, "60D", min_consensus=0.65)
    assert scen["active_coverage"] == pytest.approx(0.75)
    assert scen["active_da"] == pytest.approx(1.0)
    assert scen["scenario_mid_rh40"] > 0.80
    assert scen["scenario_profit_factor"] > 1.5

    # Low-coverage scenario (< 5 active calls) must report honest coverage, NEVER fabricate 1.0
    low_cons = np.array([0.80, 0.30, 0.25, 0.40, 0.20, 0.15, 0.35, 0.10])
    scen_low = scenario_active_metrics(y_log, p_mod, q25, q75, low_cons, "60D", min_consensus=0.65)
    assert scen_low["active_coverage"] == pytest.approx(0.125)
    assert scen_low["scenario_mid_rh40"] == 0.0

    # Extreme tiny benchmaxxing is ALWAYS blocked by Tier 2 even when scenario_rh40 looks high
    gate_fail = evaluate_long_term_quality_gate(
        {
            "n_purged_oos_samples": 120,
            "directional_accuracy": 0.56,
            "mae_vs_naive_zero": 0.99,
            "pi80_coverage": 0.80,
            "sharpe_ratio": 0.20,
            "magnitude_ratio": 0.10,
            "real_hit_40": 0.08,
            "tiny_false_hit_rate": 0.68,
            "scenario_rh40": 0.45,
        },
        "60D",
    )
    assert gate_fail.passed is False
    assert any("TinyBenchmaxxing" in r for r in gate_fail.blocking_reasons)

    # Non-collapsed point median (real_hit_40 >= 0.12) avoids hard blocker while keeping TinyFalseHit warning
    gate_warn_only = evaluate_long_term_quality_gate(
        {
            "n_purged_oos_samples": 120,
            "directional_accuracy": 0.56,
            "mae_vs_naive_zero": 0.99,
            "pi80_coverage": 0.80,
            "sharpe_ratio": 0.20,
            "magnitude_ratio": 0.25,
            "real_hit_40": 0.14,
            "tiny_false_hit_rate": 0.58,
            "scenario_rh40": 0.45,
        },
        "60D",
    )
    assert gate_warn_only.passed is True
    assert any("TinyFalseHit" in w for w in gate_warn_only.warnings)


def test_cer_overlapping_returns_no_variance_explosion_and_christoffersen_multistep():
    # 1) Overlapping 26-week (120D) returns with positive mean & realistic ~15% horizon vol
    # must NOT blow up CER into -3000 bps via HAC double-counting.
    rng = np.random.default_rng(77)
    weekly_steps = rng.normal(0.002, 0.025, size=420)
    overlapping_26w = np.convolve(weekly_steps, np.ones(26), mode="valid")
    port_r = 0.4 * overlapping_26w + 0.005  # positive risk-adjusted strategy
    cer = certainty_equivalent_return_bps(port_r, annualisation=2.0, nlags=26, gamma=3.0)
    assert cer > -500.0
    assert cer > 0.0

    # 2) Multi-step oracle hits (5-day overlapping Bernoulli draws from independent daily regime)
    # falsely reject under step=1 due to MA(4) persistence, but pass under step=5.
    oracle_flags = rng.random(200) < 0.80
    # Construct mechanical 5-day persistence where consecutive days share 4/5 of window
    shared = rng.normal(0.0, 1.0, size=205)
    w5 = np.array([shared[i : i + 5].sum() for i in range(200)])
    thr = np.quantile(np.abs(w5), 0.80)
    oracle_hits = (np.abs(w5) <= thr).astype(int)
    _, p_naive = christoffersen_cc_test(oracle_hits, alpha=0.20, step=1)
    _, p_multistep = christoffersen_cc_test(oracle_hits, alpha=0.20, step=5)
    assert p_naive < 0.05
    assert p_multistep > 0.05

    # Clustered misspecification still rejects even with step=5
    bad_hits = np.array([0] * 100 + [1] * 100, dtype=int)
    _, p_bad = christoffersen_cc_test(bad_hits, alpha=0.20, step=5)
    assert p_bad < 0.01


def test_quality_gate_v2_crps_tighter_blocker_and_non_overlapping_warnings():
    # CRPS skill = -0.10 now blocks under tightened -0.08 Tier 2 floor
    rep_crps_fail = evaluate_quality_gate_v2({**BASE_WEEKLY_METRICS, "weekly_crps_skill": -0.10})
    assert rep_crps_fail.passed is False
    assert rep_crps_fail.tier_status["probabilistic"] == "FAIL"
    assert any("WeeklyCRPSSkill=-0.1000" in r for r in rep_crps_fail.blocking_reasons)

    # Weak n=23 non-overlapping Sharpe/DA and sign bias gap emit warnings ONLY (never block)
    rep_warn_only = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_non_overlapping_n": 23,
            "weekly_non_overlapping_sharpe": -1.24,
            "weekly_non_overlapping_da": 0.43,
            "weekly_pred_positive_rate": 0.72,
            "weekly_actual_positive_rate": 0.46,
        }
    )
    assert rep_warn_only.passed is True
    assert any("WeeklyNonOverlapSharpe" in w for w in rep_warn_only.warnings)
    assert any("WeeklyNonOverlapDA" in w for w in rep_warn_only.warnings)
    assert any("WeeklySignBiasGap" in w for w in rep_warn_only.warnings)


def test_long_term_quality_gate_brier_vs_prior_warning():
    from app.quality_gate import evaluate_long_term_quality_gate

    base_lt = {
        "n_samples": 400,
        "directional_accuracy": 0.59,
        "mae_vs_naive_zero": 0.98,
        "pi80_coverage": 0.79,
        "sharpe_ratio": 0.35,
        "sized_sharpe_ratio": 0.32,
        "magnitude_ratio": 0.42,
        "quantile_crossing_rate": 0.0,
        "crps_skill": 0.01,
        "winkler_skill": 0.01,
        "cc_p_value": 0.25,
        "mz_beta": 0.65,
        "pt_p_value": 0.01,
        "cw_p_value": 0.02,
        "delta_cer_bps": 180.0,
        "dsr": 0.45,
        "ccc": 0.12,
        "real_hit_40": 0.24,
        "brier_score": 0.6400,
        "brier_score_prior_baseline": 0.6650,
    }
    rep_ok = evaluate_long_term_quality_gate(base_lt, "60D")
    assert rep_ok.passed is True
    assert not any("Brier=" in w for w in rep_ok.warnings)

    rep_warn = evaluate_long_term_quality_gate(
        {**base_lt, "brier_score": 0.6750, "brier_score_prior_baseline": 0.6650},
        "60D",
    )
    assert rep_warn.passed is True
    assert any("Brier=0.6750 > Prior=0.6650" in w for w in rep_warn.warnings)

