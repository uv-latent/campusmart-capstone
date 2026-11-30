"""Outlier detection utilities from Session 8: IQR and Z-score."""
from __future__ import annotations

import numpy as np
import pandas as pd


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


def flag_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    lower, upper = iqr_bounds(series, factor)
    values = pd.to_numeric(series, errors="coerce")
    return (values < lower) | (values > upper)


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=1)
    if not std or np.isnan(std):
        return pd.Series(0.0, index=series.index)
    return (values - values.mean()) / std


def flag_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    return zscore(series).abs() > threshold


def add_outlier_flags(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add *_iqr_outlier, *_zscore and *_is_outlier columns plus a summary table."""
    out = df.copy()
    rows = []
    for col in columns:
        if col not in out.columns:
            continue
        iqr_flag = flag_iqr(out[col])
        z = zscore(out[col])
        z_flag = z.abs() > 3
        out[f"{col}_iqr_outlier"] = iqr_flag.astype(int)
        out[f"{col}_zscore"] = z.round(3)
        out[f"{col}_is_outlier"] = (iqr_flag | z_flag).astype(int)
        lower, upper = iqr_bounds(out[col])
        rows.append(
            {
                "column": col,
                "iqr_lower": round(lower, 2),
                "iqr_upper": round(upper, 2),
                "iqr_outliers": int(iqr_flag.sum()),
                "zscore_outliers": int(z_flag.sum()),
                "combined_outliers": int((iqr_flag | z_flag).sum()),
            }
        )
    return out, pd.DataFrame(rows)


def cap_outliers(series: pd.Series, factor: float = 1.5) -> pd.Series:
    lower, upper = iqr_bounds(series, factor)
    return pd.to_numeric(series, errors="coerce").clip(lower=lower, upper=upper)
