"""Tests validating GitHub Actions workflows and the read-only long_term_audit CLI."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest.mock import patch

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_workflow(filename: str) -> dict[str, Any]:
    path = WORKFLOWS_DIR / filename
    assert path.exists(), f"Missing workflow file: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Workflow {filename} did not parse to a mapping"
    return data


def _workflow_on(doc: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses bare `on:` as boolean True.
    triggers = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(triggers, dict), f"Missing trigger block in workflow: {doc.get('name')}"
    return triggers


def test_all_workflows_parse_with_names_timeouts_and_valid_pip_caches() -> None:
    expected_files = {
        "tests.yml",
        "hf-sync.yml",
        "daily-pipeline.yml",
        "tft-training.yml",
        "long-term-audit.yml",
        "backtest.yml",
        "tft-deterministic-validation.yml",
        "tft-realtime-benchmark-audit.yml",
        "screener-schedule.yml",
    }
    actual_files = {p.name for p in WORKFLOWS_DIR.glob("*.yml")}
    assert expected_files == actual_files

    for filename in sorted(expected_files):
        doc = _load_workflow(filename)
        name = doc.get("name")
        assert isinstance(name, str) and name.strip(), f"{filename} must define a non-empty name"
        _workflow_on(doc)

        jobs = doc.get("jobs")
        assert isinstance(jobs, dict) and jobs, f"{filename} must define at least one job"
        for job_id, job in jobs.items():
            assert isinstance(job, dict)
            # Reusable workflow caller jobs (`uses:`) cannot specify timeout-minutes.
            if "uses" not in job:
                assert isinstance(job.get("timeout-minutes"), int) and job["timeout-minutes"] > 0, (
                    f"{filename}:{job_id} must set positive timeout-minutes"
                )
            for step in job.get("steps") or []:
                uses = str(step.get("uses") or "")
                with_cfg = step.get("with") or {}
                if uses.startswith("actions/setup-python") and with_cfg.get("cache") == "pip":
                    assert with_cfg.get("cache-dependency-path"), (
                        f"{filename}:{job_id} setup-python uses pip cache without cache-dependency-path"
                    )


def test_cross_workflow_contracts_and_retired_legacy_inputs() -> None:
    tests_wf = _load_workflow("tests.yml")
    hf_sync_wf = _load_workflow("hf-sync.yml")
    daily_wf = _load_workflow("daily-pipeline.yml")
    tft_wf = _load_workflow("tft-training.yml")
    screener_wf = _load_workflow("screener-schedule.yml")
    lt_audit_wf = _load_workflow("long-term-audit.yml")

    # hf-sync must listen to the exact Tests workflow name.
    hf_triggers = _workflow_on(hf_sync_wf)
    assert hf_triggers["workflow_run"]["workflows"] == [tests_wf["name"]]

    # Daily pipeline retires manual train_model choice and always passes train_model=false.
    daily_triggers = _workflow_on(daily_wf)
    dispatch = daily_triggers.get("workflow_dispatch") or {}
    assert "train_model" not in (dispatch.get("inputs") or {})
    daily_script = daily_wf["jobs"]["trigger-pipeline"]["steps"][0]["run"]
    assert "train_model=false" in daily_script

    # Weekly scheduled TFT training skips 108-min Optuna and uses fixed known_good defaults.
    tft_triggers = _workflow_on(tft_wf)
    tft_inputs = (tft_triggers.get("workflow_dispatch") or {}).get("inputs") or {}
    assert tft_inputs["run_hyperopt"]["default"] == "false"
    hyperopt_if = str(tft_wf["jobs"]["hyperopt"].get("if") or "")
    assert "workflow_dispatch" in hyperopt_if and "run_hyperopt == 'true'" in hyperopt_if

    # Chained backtest contracts remain intact.
    assert tft_wf["jobs"]["backtest"]["uses"] == "./.github/workflows/backtest.yml"
    screener_steps = "\n".join(str(s.get("run") or "") for s in screener_wf["jobs"]["screener-pipeline"]["steps"])
    assert "gh workflow run backtest.yml" in screener_steps

    # Long-term audit schedule sits cleanly on Sunday between Screener and 5D TFT Training.
    lt_triggers = _workflow_on(lt_audit_wf)
    assert lt_triggers["schedule"][0]["cron"] == "30 19 * * 0"

    # Promotion must dispatch daily-pipeline.yml for immediate DB snapshot refresh.
    train_job = tft_wf["jobs"]["train"]
    train_steps = "\n".join(str(s.get("run") or "") for s in train_job["steps"])
    assert "gh workflow run daily-pipeline.yml" in train_steps
    assert (train_job.get("permissions") or {}).get("actions") == "write"

    # Long-term audit runs strictly on schedule and pins 3.11.15 + constraints-tft.txt.
    lt_steps = "\n".join(str(s.get("run") or "") for s in lt_audit_wf["jobs"]["long-term-audit"]["steps"])
    assert "github.event_name" in lt_steps and "--strict" in lt_steps

    # All Python workflows pin 3.11.15 + constraints-tft.txt, and no Node-20 legacy tags remain.
    for filename in ("tests.yml", "tft-training.yml", "backtest.yml", "screener-schedule.yml", "long-term-audit.yml", "tft-deterministic-validation.yml", "tft-realtime-benchmark-audit.yml", "hf-sync.yml"):
        wf = _load_workflow(filename)
        for job_id, job in (wf.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                uses = str(step.get("uses") or "")
                assert not any(
                    uses.startswith(f"{act}@v4") or uses.startswith(f"{act}@v5")
                    for act in (
                        "actions/checkout",
                        "actions/setup-python",
                        "actions/cache",
                        "actions/upload-artifact",
                        "actions/download-artifact",
                        "actions/setup-node",
                    )
                ), f"Deprecated Node 20 action tag in {filename}:{job_id}: {uses}"
                if uses.startswith("actions/setup-python"):
                    with_cfg = step.get("with") or {}
                    assert with_cfg.get("python-version") == "3.11.15", f"{filename}:{job_id} python-version"
                    assert "constraints-tft.txt" in str(with_cfg.get("cache-dependency-path") or ""), (
                        f"{filename}:{job_id} missing constraints-tft.txt in cache-dependency-path"
                    )


def _make_sample_outlook_response(*, gate_fail: bool = False):
    from long_term.schemas import (
        LongTermEnsembleComponents,
        LongTermHorizonForecast,
        LongTermOutlookResponse,
        LongTermValidationSummary,
    )

    comp = LongTermEnsembleComponents(
        macro_ridge_return=0.03,
        theta_damped_return=0.02,
        macro_ridge_weight=0.30,
        theta_weight=0.10,
        realized_vol_annualized=0.22,
        horizon_vol=0.06,
        cqr_q10_width=0.08,
        cqr_q90_width=0.08,
        consensus_agreement=0.82,
    )
    forecast_60 = LongTermHorizonForecast(
        horizon_key="60D",
        horizon_label="1 Quarter (60D)",
        horizon_days=60,
        horizon_weeks=12,
        target_date="2027-02-19",
        reference_price=5.00,
        target_price_q50=5.15,
        expected_return=0.03,
        expected_return_pct=3.0,
        expected_log_return=0.0296,
        price_q10=4.50,
        price_q25=4.80,
        price_q75=5.45,
        price_q90=5.75,
        return_q10=-0.10,
        return_q25=-0.04,
        return_q75=0.09,
        return_q90=0.15,
        stance="BULLISH",
        prob_bullish=0.58,
        prob_neutral=0.24,
        prob_bearish=0.18,
        conviction=0.66,
        conviction_label="HIGH",
        regime_threshold_pct=3.5,
        signal_active=True,
        scenario_mid_return=0.06,
        scenario_mid_price=5.30,
        scenario_target_return=0.09,
        scenario_target_price=5.45,
        invalidation_return=-0.04,
        invalidation_price=4.80,
        components=comp,
    )
    val_60 = LongTermValidationSummary(
        horizon_key="60D",
        horizon_weeks=12,
        purge_gap_weeks=12,
        annualisation=4.0,
        n_folds=4,
        n_purged_oos_samples=160,
        n_non_overlapping_samples=14,
        directional_accuracy=0.60,
        non_overlapping_da=0.61,
        mae_vs_naive_zero=1.20 if gate_fail else 0.96,
        mae_vs_theta=0.92,
        theta_directional_accuracy=0.51,
        sharpe_ratio=-0.40 if gate_fail else 0.72,
        non_overlapping_sharpe=0.75,
        pi80_coverage=0.80,
        pi50_coverage=0.50,
        pinball_loss_mean=0.02,
        pinball_skill_vs_empirical=0.05,
        brier_score=0.52,
        regime_accuracy=0.54,
        quantile_crossing_rate=0.0,
        magnitude_ratio=0.45,
        crps_skill=0.04,
        winkler_skill=0.03,
        ccc=0.21,
        real_hit_40=0.28,
        tiny_false_hit_rate=0.22,
        r2_zero=0.08,
        scenario_rh40=0.49,
        scenario_profit_factor=2.40,
        delta_cer_bps=120.0,
    )
    return LongTermOutlookResponse(
        status="ok",
        symbol="HG=F",
        as_of_date="2026-11-27",
        model_version="lt_committee_v5",
        source="snapshot",
        current_price=5.00,
        available_horizons=["60D"],
        default_horizon="60D",
        horizons={"60D": forecast_60},
        validation={"60D": val_60},
    )


def test_long_term_audit_cli_outputs_json_markdown_and_enforces_strict(tmp_path: pathlib.Path) -> None:
    from scripts.long_term_audit import run_audit

    out_json = tmp_path / "audit.json"
    summary_md = tmp_path / "summary.md"

    with patch("scripts.long_term_audit.generate_long_term_outlook_report", return_value=_make_sample_outlook_response(gate_fail=False)):
        rc = run_audit(
            symbol="HG=F",
            lookback_years=15,
            allow_network=False,
            output_path=out_json,
            summary_md_path=summary_md,
            strict=True,
        )

    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["gates"]["60D"]["passed"] is True
    md_text = summary_md.read_text(encoding="utf-8")
    assert "lt_committee_v5" in md_text
    assert "$5.30–$5.45" in md_text
    assert "| RH40 | ScenRH40 |" in md_text
    assert "28.0%" in md_text
    assert "49.0%" in md_text
    assert "PASS" in md_text

    # Strict mode returns non-zero when Quality Gate breaches, non-strict returns 0.
    with patch("scripts.long_term_audit.generate_long_term_outlook_report", return_value=_make_sample_outlook_response(gate_fail=True)):
        rc_strict = run_audit(symbol="HG=F", allow_network=False, strict=True)
        rc_relaxed = run_audit(symbol="HG=F", allow_network=False, strict=False)
    assert rc_strict == 1
    assert rc_relaxed == 0
