"""Automated profiling with graceful fallback (Session 10)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def build_profile(frames: Dict[str, pd.DataFrame], output_path: str | Path) -> str:
    """Create a standalone HTML profile. Uses ydata-profiling when available."""
    output_path = Path(output_path)
    try:
        from ydata_profiling import ProfileReport  # type: ignore

        merged = frames["orders"].copy()
        profile = ProfileReport(merged, title="CampusMart Orders Profile", minimal=True)
        profile.to_file(output_path)
        return "ydata-profiling"
    except Exception:
        pass

    parts = [
        "<html><head><meta charset='utf-8'><title>CampusMart Data Profile</title>",
        "<style>body{font-family:Segoe UI,Arial;margin:32px;color:#20303c}table{border-collapse:collapse;margin-bottom:28px;width:100%}"
        "th,td{border:1px solid #d0d7de;padding:6px 9px;font-size:13px}th{background:#eef4f8}h1{color:#176b87}</style></head><body>",
        "<h1>CampusMart Automated Data Profile</h1>",
        "<p>Generated locally from synthetic data. Fallback profiler (pandas) used because ydata-profiling is optional.</p>",
    ]
    for name, df in frames.items():
        parts.append(f"<h2>{name} — {df.shape[0]} rows × {df.shape[1]} columns</h2>")
        parts.append("<h3>Structure and missing values</h3>")
        structure = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "non_null": df.notna().sum(),
                "missing": df.isna().sum(),
                "unique": df.nunique(),
            }
        )
        parts.append(structure.to_html())
        numeric = df.select_dtypes(include="number")
        if not numeric.empty:
            parts.append("<h3>Numeric summary</h3>")
            parts.append(numeric.describe().T.round(2).to_html())
    parts.append("</body></html>")
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return "pandas-fallback"
