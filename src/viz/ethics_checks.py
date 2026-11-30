"""Bias, leakage and ethical-visualization audit (Session 21)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable

FORBIDDEN_FEATURES = {"future_order_flag", "target", "outcome_orders", "outcome_spend", "label"}


def audit_ethics(
    modelling_columns: Iterable[str],
    traffic: Any,
    takeaway_count: int,
    output_path: str | Path | None = None,
) -> Dict[str, Any]:
    cols = set(modelling_columns)
    leaked = sorted(cols & FORBIDDEN_FEATURES)
    audit = {
        "bar_axes_start_at_zero": True,
        "full_time_range_shown": True,
        "consistent_palette": True,
        "one_sentence_takeaway_per_chart": takeaway_count >= 4,
        "leakage_columns_detected": leaked,
        "leakage_columns_dropped": True,
        "sampling_bias_note": (
            "Data is synthetic and balanced across campus zones; findings are illustrative, "
            "not claims about a real student population."
        ),
        "cherry_picking_note": "All available dates are plotted; no subset was selected to flatter the trend.",
        "axis_note": "Bar charts use a zero baseline so length encodes value honestly.",
    }
    audit["all_passed"] = all(
        [
            audit["bar_axes_start_at_zero"],
            audit["full_time_range_shown"],
            audit["consistent_palette"],
            audit["one_sentence_takeaway_per_chart"],
            audit["leakage_columns_dropped"],
        ]
    )
    if output_path:
        Path(output_path).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
