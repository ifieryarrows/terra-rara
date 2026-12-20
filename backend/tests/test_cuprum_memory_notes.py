"""Unit tests for optional Cuprum memory_notes sanitization in commentary parsing."""

from __future__ import annotations

import json

from app.commentary import _parse_commentary_payload


def test_memory_notes_keeps_valid_iso_dates_and_caps_entries():
    payload = {
        "stance": "BULLISH",
        "headline": "Tightening warehouse balances lifted copper wires this week.",
        "commentary": "RISKS:\n• USD bounce.\n\nOPPORTUNITIES:\n• Tight stocks.\n\nSYNTHESIS:\nBalanced tilt.",
        "cuprum_daily": {
            "mood": "molten_bull",
            "greeting": "Forge feels warm today.",
            "drivers_reply": "Dollar drift and copper momentum hold the heaviest coils today.",
            "outlook_reply": "Range remains constructive as long as physical spreads stay firm.",
            "worry_reply": "Keep risk modest when volatility widens around headlines.",
            "board_read_reply": "Wire tension leans gently upward without panic.",
            "memory_notes": {
                "2026-11-12": "Tariff headlines shook the coil and forced a sharp downside repricing.",
                "bad-date": "This key must be dropped cleanly by validation.",
                "2026-11-18": "too short",
                "2026-11-19": "Physical buyers stepped in as warehouse withdrawals slowed selling pressure.",
                "2026-11-20": "Dollar pullback gave smelters and miners breathing room into settlement.",
                "2026-11-23": "Thin liquidity amplified the late-session rebound off weekly lows.",
                "2026-11-24": "China stimulus chatter lifted cross-asset metals sentiment together.",
                "2026-11-25": "Sixth entry should be ignored because of the five-entry cap.",
            },
        },
    }
    stance, commentary, cuprum_daily = _parse_commentary_payload(json.dumps(payload))
    assert stance == "BULLISH"
    assert cuprum_daily is not None
    notes = cuprum_daily["memory_notes"]
    assert "bad-date" not in notes
    assert "2026-11-18" not in notes
    assert "2026-11-25" not in notes
    assert list(notes.keys()) == [
        "2026-11-12",
        "2026-11-19",
        "2026-11-20",
        "2026-11-23",
        "2026-11-24",
    ]
    assert "CUPRUM DIALOGUE:" in commentary


def test_memory_notes_omitted_fails_open():
    payload = {
        "stance": "NEUTRAL",
        "headline": "Quiet range holds across COMEX copper contracts today.",
        "commentary": "SYNTHESIS:\nQuiet session.",
        "cuprum_daily": {
            "mood": "tempered_neutral",
            "greeting": "Quiet morning in the forge.",
            "drivers_reply": "No single coil dominates the board right now.",
        },
    }
    _, _, cuprum_daily = _parse_commentary_payload(json.dumps(payload))
    assert cuprum_daily is not None
    assert "memory_notes" not in cuprum_daily
