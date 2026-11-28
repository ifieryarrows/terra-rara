"""
CI quality gate for TFT-ASRO training.

Reads tft_metadata.json written by trainer.py and exits non-zero when
metrics fall below deployment thresholds.

Thin wrapper that delegates threshold logic to `app.quality_gate` so that
GitHub Actions CI and the FastAPI runtime always agree on the rules.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

BACKEND_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.quality_gate import evaluate_quality_gate_v2

META_PATH = pathlib.Path(os.environ.get("TFT_METADATA_PATH", "/tmp/models/tft/tft_metadata.json"))


def main() -> int:
    if not META_PATH.exists():
        print("No metadata file found - quality gate cannot evaluate training output")
        return 1

    data = json.loads(META_PATH.read_text(encoding="utf-8-sig"))
    metrics = data.get("test_metrics", {})
    da = metrics.get("directional_accuracy", 0.5)
    sharpe = metrics.get("sharpe_ratio", 0.0)
    vr = metrics.get("variance_ratio", 1.0)
    tail_capture = metrics.get("tail_capture_rate")
    quantile_crossing = metrics.get("quantile_crossing_rate")
    median_gap_max = metrics.get("median_sort_gap_max")
    pi80_width = metrics.get("pi80_width")
    pi96_width = metrics.get("pi96_width")
    weekly_da = metrics.get("weekly_directional_accuracy")
    weekly_mr = metrics.get("weekly_magnitude_ratio")
    weekly_tail = metrics.get("weekly_tail_capture_rate")
    weekly_pi80 = metrics.get("weekly_pi80_coverage")
    weekly_pi80_width = metrics.get("weekly_pi80_width")
    weekly_pi80_width_ratio = metrics.get("weekly_pi80_width_ratio")
    weekly_pi96 = metrics.get("weekly_pi96_coverage")
    weekly_pi96_width = metrics.get("weekly_pi96_width")
    weekly_pi96_width_ratio = metrics.get("weekly_pi96_width_ratio")
    weekly_qcross = metrics.get("weekly_quantile_crossing_rate")
    weekly_sorted_qcross = metrics.get("weekly_sorted_quantile_crossing_rate")
    weekly_gap = metrics.get("weekly_median_sort_gap_max")
    weekly_samples = metrics.get("weekly_sample_count")
    weekly_pred_positive_rate = metrics.get("weekly_pred_positive_rate")
    weekly_actual_positive_rate = metrics.get("weekly_actual_positive_rate")
    weekly_mae_naive = metrics.get("weekly_mae_vs_naive_zero")
    weekly_sharpe_hac = metrics.get("weekly_sharpe_ratio_hac")
    if weekly_sharpe_hac is None:
        weekly_sharpe_hac = metrics.get("weekly_sharpe_ratio")
    weekly_pinball = metrics.get("weekly_pinball_loss")
    weekly_ordered_qcross = metrics.get("weekly_ordered_quantile_crossing_rate")
    weekly_no_sharpe = metrics.get("weekly_non_overlapping_sharpe")
    weekly_no_da = metrics.get("weekly_non_overlapping_da")

    def _fmt(val) -> str:
        try:
            return f"{float(val):.4f}" if val is not None else "n/a"
        except (TypeError, ValueError):
            return str(val)

    print(
        "Quality gate metrics: "
        f"DA={_fmt(da)} Sharpe={_fmt(sharpe)} VR={_fmt(vr)} "
        f"Tail={tail_capture if tail_capture is not None else 'n/a'} "
        f"QCross={quantile_crossing if quantile_crossing is not None else 'n/a'}"
    )
    print(
        "Weekly gate metrics: "
        f"WeeklyDA={weekly_da} WeeklySharpeHAC={weekly_sharpe_hac} "
        f"WeeklyNonOverlapSharpe={weekly_no_sharpe} WeeklyNonOverlapDA={weekly_no_da} "
        f"WeeklyMR={weekly_mr} WeeklyMAEvsNaive={weekly_mae_naive} WeeklyPinball={weekly_pinball} "
        f"WeeklyPI80={weekly_pi80} WeeklyPI80WidthRatio={weekly_pi80_width_ratio} "
        f"WeeklyPI96={weekly_pi96} WeeklyPI96WidthRatio={weekly_pi96_width_ratio} "
        f"WeeklyQCross={weekly_qcross} WeeklySortedQCross={weekly_sorted_qcross} "
        f"WeeklyOrderedQCross={weekly_ordered_qcross} "
        f"WeeklyPredPositive={weekly_pred_positive_rate} "
        f"WeeklyActualPositive={weekly_actual_positive_rate} "
        f"WeeklyN={weekly_samples}"
    )

    report = evaluate_quality_gate_v2(metrics)
    print(
        "Quality gate tiers: "
        f"score={report.quality_score:.1f}/100 "
        f"structural={report.tier_status['structural']} "
        f"probabilistic={report.tier_status['probabilistic']} "
        f"utility={report.tier_status['econometric_utility']}"
    )
    for warning in report.warnings:
        print(f"QUALITY GATE WARNING: {warning}")

    if report.passed:
        print("QUALITY GATE: PASSED")
        return 0

    print(f"QUALITY GATE: FAILED — {report.blocking_reasons}")
    print("Model checkpoint will NOT be promoted. Previous checkpoint retained.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
