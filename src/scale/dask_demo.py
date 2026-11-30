"""Dask scalability demonstration with pandas fallback."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def run_dask_demo(config: Dict[str, Any], reports_dir: str | Path) -> Dict[str, Any]:
    """Compute aggregates on the larger generated CSV using Dask when available."""
    reports_dir = Path(reports_dir)
    path = config["paths"]["raw_abs"] / "traffic_hourly_large.csv"
    result: Dict[str, Any] = {"file": str(path), "rows": sum(1 for _ in open(path, encoding="utf-8")) - 1}

    try:
        import dask.dataframe as dd

        ddf = dd.read_csv(str(path))
        result["engine"] = "dask"
        result["mean_visitors"] = round(float(ddf["visitors"].mean().compute()), 2)
        result["total_revenue"] = round(float(ddf["revenue"].sum().compute()), 2)
        result["north_revenue"] = round(
            float(ddf[ddf["store_id"] == "North"]["revenue"].sum().compute()), 2
        )
        result["partitions"] = ddf.npartitions
    except Exception as exc:  # noqa: BLE001
        pdf = pd.read_csv(path)
        result["engine"] = "pandas-fallback"
        result["error"] = str(exc)
        result["mean_visitors"] = round(float(pdf["visitors"].mean()), 2)
        result["total_revenue"] = round(float(pdf["revenue"].sum()), 2)
        result["north_revenue"] = round(float(pdf.loc[pdf["store_id"] == "North", "revenue"].sum()), 2)

    (reports_dir / "scalability_demo.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
