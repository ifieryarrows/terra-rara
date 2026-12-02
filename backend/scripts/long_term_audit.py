"""Read-only purged walk-forward audit CLI for the Long-Term Outlook Engine (`lt_committee_v5`).

Runs `generate_long_term_outlook_report` without mutating database snapshots,
evaluates each horizon against the 3-tier scientific Quality Gate
(`evaluate_long_term_quality_gate`), and writes optional JSON + Markdown reports
for GitHub Actions step summaries.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any, Optional

BACKEND_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.quality_gate import evaluate_long_term_quality_gate  # noqa: E402
from long_term.schemas import LongTermOutlookResponse  # noqa: E402
from long_term.service import generate_long_term_outlook_report  # noqa: E402

HORIZON_ORDER = ("20D", "60D", "120D")


def _fmt_pct(value: Optional[float], digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    pct = float(value) * 100.0
    prefix = "+" if signed and pct > 0 else ""
    return f"{prefix}{pct:.{digits}f}%"


def _fmt_num(value: Optional[float], digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    val = float(value)
    prefix = "+" if signed and val > 0 else ""
    return f"{prefix}{val:.{digits}f}"


def build_audit_payload(response: LongTermOutlookResponse) -> dict[str, Any]:
    """Build a structured audit dictionary with per-horizon Quality Gate v2/v3 reports."""
    gates: dict[str, Any] = {}
    horizons_summary: dict[str, Any] = {}

    ordered_keys = [k for k in HORIZON_ORDER if k in response.horizons or k in response.validation]
    for extra in response.horizons:
        if extra not in ordered_keys:
            ordered_keys.append(extra)
    for extra in response.validation:
        if extra not in ordered_keys:
            ordered_keys.append(extra)

    all_passed = response.status == "ok" and bool(ordered_keys)

    for hkey in ordered_keys:
        forecast = response.horizons.get(hkey)
        validation = response.validation.get(hkey)

        if validation is not None:
            val_dict = validation.model_dump(mode="json")
            gate = evaluate_long_term_quality_gate(val_dict, hkey)
            gate_dict = {
                "passed": gate.passed,
                "quality_score": gate.quality_score,
                "tier_status": gate.tier_status,
                "blocking_reasons": gate.blocking_reasons,
                "warnings": gate.warnings,
            }
            if not gate.passed:
                all_passed = False
        else:
            val_dict = None
            gate_dict = {
                "passed": False,
                "quality_score": 0.0,
                "tier_status": {"structural": "FAIL", "probabilistic": "FAIL", "econometric_utility": "FAIL"},
                "blocking_reasons": [f"LT[{hkey}] Missing purged walk-forward validation telemetry"],
                "warnings": [],
            }
            all_passed = False

        gates[hkey] = gate_dict
        horizons_summary[hkey] = {
            "forecast": forecast.model_dump(mode="json") if forecast is not None else None,
            "validation": val_dict,
            "gate": gate_dict,
        }

    return {
        "status": response.status,
        "symbol": response.symbol,
        "as_of_date": response.as_of_date,
        "model_version": response.model_version,
        "current_price": response.current_price,
        "all_passed": all_passed,
        "data_window": response.data_window.model_dump(mode="json") if response.data_window else None,
        "gates": gates,
        "horizons": horizons_summary,
        "message": response.message,
    }


def _format_zone_cell(forecast: Optional[dict[str, Any]]) -> str:
    if not forecast:
        return "n/a"
    signal_active = forecast.get("signal_active")
    if signal_active is None:
        signal_active = forecast.get("stance") in {"BULLISH", "BEARISH"}
    if (
        signal_active
        and forecast.get("scenario_mid_price") is not None
        and forecast.get("scenario_target_price") is not None
    ):
        mid_p = float(forecast["scenario_mid_price"])
        tgt_p = float(forecast["scenario_target_price"])
        mid_r = forecast.get("scenario_mid_return")
        tgt_r = forecast.get("scenario_target_return")
        if mid_r is not None and tgt_r is not None:
            return f"${mid_p:.2f}–${tgt_p:.2f} ({_fmt_pct(mid_r, 1, True)}..{_fmt_pct(tgt_r, 1, True)})"
        return f"${mid_p:.2f}–${tgt_p:.2f}"
    q25 = forecast.get("price_q25")
    q75 = forecast.get("price_q75")
    if q25 is not None and q75 is not None:
        return f"Hold ${float(q25):.2f}–${float(q75):.2f}"
    return "n/a"


def format_markdown_summary(audit_payload: dict[str, Any]) -> str:
    """Format the structured audit payload as a concise GitHub Step Summary Markdown report."""
    lines = [
        f"### Long-Term Purged Walk-Forward Audit (`{audit_payload.get('model_version') or 'unknown'}`)",
        "",
        (
            f"- **Symbol:** `{audit_payload.get('symbol')}` · **As-of:** `{audit_payload.get('as_of_date') or 'n/a'}` · "
            f"**Spot:** `${_fmt_num(audit_payload.get('current_price'), 4)}` · "
            f"**Gate Status:** `{'ALL PASS' if audit_payload.get('all_passed') else 'BREACH'}`"
        ),
        "",
    ]

    horizons = audit_payload.get("horizons") or {}
    if not horizons:
        lines.append(f"_No horizon validation available (`{audit_payload.get('message') or 'unavailable'}`)._")
        return "\n".join(lines)

    lines.extend(
        [
            "| Horizon | Stance | Scenario / Hold Zone | Invalidation | q50 Median | OOS DA | NO-DA | RH40 | ScenRH40 | PF | CCC | R² | PI80 | Gate |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    issue_lines: list[str] = []
    for hkey, entry in horizons.items():
        fc = entry.get("forecast") or {}
        val = entry.get("validation") or {}
        gate = entry.get("gate") or {}

        stance = fc.get("stance") or "n/a"
        zone = _format_zone_cell(fc)
        inv = fc.get("invalidation_price")
        inv_str = f"${float(inv):.2f}" if inv is not None else "—"
        q50_p = fc.get("target_price_q50")
        q50_ret = fc.get("expected_return")
        q50_str = f"${float(q50_p):.2f} ({_fmt_pct(q50_ret, 1, True)})" if q50_p is not None else "n/a"

        rh40 = val.get("real_hit_40")
        scen_rh40 = val.get("scenario_rh40")
        gate_label = f"{'PASS' if gate.get('passed') else 'FAIL'} ({_fmt_num(gate.get('quality_score'), 1)})"

        lines.append(
            f"| **{hkey}** | `{stance}` | {zone} | {inv_str} | {q50_str} | "
            f"{_fmt_pct(val.get('directional_accuracy'), 1)} | {_fmt_pct(val.get('non_overlapping_da'), 1)} | "
            f"{_fmt_pct(rh40, 1)} | {_fmt_pct(scen_rh40, 1)} | {_fmt_num(val.get('scenario_profit_factor'), 2)} | "
            f"{_fmt_num(val.get('ccc'), 3, True)} | {_fmt_pct(val.get('r2_zero'), 1, True)} | "
            f"{_fmt_pct(val.get('pi80_coverage'), 0)} | `{gate_label}` |"
        )

        for reason in gate.get("blocking_reasons") or []:
            issue_lines.append(f"- **[BLOCKING {hkey}]** {reason}")
        for warn in gate.get("warnings") or []:
            issue_lines.append(f"- **[WARN {hkey}]** {warn}")

    if issue_lines:
        lines.extend(["", "#### Gate Diagnostics", *issue_lines])

    return "\n".join(lines)


def _open_readonly_session():
    if not os.environ.get("DATABASE_URL", "").strip():
        return None
    try:
        from app.db import SessionLocal

        return SessionLocal()
    except Exception:
        return None


def run_audit(
    *,
    symbol: str = "HG=F",
    lookback_years: int = 15,
    allow_network: bool = True,
    output_path: Optional[pathlib.Path] = None,
    summary_md_path: Optional[pathlib.Path] = None,
    strict: bool = False,
) -> int:
    """Execute the read-only purged walk-forward audit and emit reports."""
    session = _open_readonly_session()
    try:
        response = generate_long_term_outlook_report(
            session=session,
            symbol=symbol,
            allow_network=allow_network,
            lookback_years=lookback_years,
        )
    finally:
        if session is not None:
            try:
                session.rollback()
            except Exception:
                pass
            try:
                session.close()
            except Exception:
                pass

    audit_payload = build_audit_payload(response)
    markdown = format_markdown_summary(audit_payload)
    print(markdown)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if summary_md_path is not None:
        summary_md_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if summary_md_path.exists() else "w"
        with summary_md_path.open(mode, encoding="utf-8") as fh:
            if mode == "a":
                fh.write("\n\n")
            fh.write(markdown + "\n")

    if not audit_payload["all_passed"]:
        breach_parts: list[str] = []
        for hkey, gate_info in (audit_payload.get("gates") or {}).items():
            if not gate_info.get("passed"):
                reasons = "; ".join(gate_info.get("blocking_reasons") or ["failed"])
                breach_parts.append(f"{hkey}: {reasons}")
        breach_summary = " | ".join(breach_parts) or "Quality Gate breach"
        if os.environ.get("GITHUB_ACTIONS") == "true":
            level = "::error::" if strict else "::warning::"
            suffix = "" if strict else " (non-strict)"
            print(f"{level}Long-Term v5 Quality Gate BREACH{suffix}: {breach_summary}")

    if strict and not audit_payload["all_passed"]:
        return 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only purged walk-forward audit for lt_committee_v5.")
    parser.add_argument("--symbol", default="HG=F", help="Target futures symbol (default: HG=F)")
    parser.add_argument("--lookback-years", type=int, default=15, help="Weekly lookback years (default: 15)")
    parser.add_argument("--output", type=pathlib.Path, default=None, help="Optional path to write JSON audit payload")
    parser.add_argument(
        "--summary-md",
        type=pathlib.Path,
        default=None,
        help="Optional path to write/append Markdown summary (e.g. $GITHUB_STEP_SUMMARY)",
    )
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any horizon breaches the Quality Gate")
    parser.add_argument("--offline", action="store_true", help="Disable external yfinance/FRED downloads")
    args = parser.parse_args(argv)

    return run_audit(
        symbol=args.symbol,
        lookback_years=args.lookback_years,
        allow_network=not args.offline,
        output_path=args.output,
        summary_md_path=args.summary_md,
        strict=args.strict,
    )


if __name__ == "__main__":
    raise SystemExit(main())
