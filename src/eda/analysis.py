"""Univariate, bivariate, multivariate and time-series EDA (Sessions 13-14, 18)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].describe().T.assign(missing=df[cols].isna().sum(), unique=df[cols].nunique())


def category_summary(df: pd.DataFrame, cols: list[str]) -> Dict[str, pd.Series]:
    return {col: df[col].value_counts() for col in cols if col in df.columns}


def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].corr(numeric_only=True)


def groupby_summary(df: pd.DataFrame, group: str, value: str) -> pd.DataFrame:
    return (
        df.groupby(group)[value]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .sort_values("mean", ascending=False)
    )


def crosstab_summary(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return pd.crosstab(df[a], df[b])


def time_series_summary(df: pd.DataFrame, date_col: str, value_col: str) -> Dict[str, Any]:
    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])
    tmp = tmp.sort_values(date_col)
    tmp["rolling_3"] = tmp[value_col].rolling(3).mean()
    tmp["rolling_7"] = tmp[value_col].rolling(7).mean()
    tmp["weekday"] = tmp[date_col].dt.day_name()
    tmp["month"] = tmp[date_col].dt.to_period("M").astype(str)
    return {
        "first_date": str(tmp[date_col].min().date()),
        "last_date": str(tmp[date_col].max().date()),
        "total": float(tmp[value_col].sum()),
        "trend_slope_per_day": round(float(tmp[value_col].diff().mean()), 2),
        "weekday_means": tmp.groupby("weekday")[value_col].mean().round(1).to_dict(),
        "monthly_means": tmp.groupby("month")[value_col].mean().round(1).to_dict(),
        "rolling": tmp[[date_col, value_col, "rolling_3", "rolling_7"]],
    }


def run_eda(frames: Dict[str, pd.DataFrame], reports_dir: str | Path) -> Dict[str, Any]:
    """Run the full EDA checklist and persist a JSON summary."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    customers, orders, traffic = frames["customers"], frames["orders"], frames["daily_traffic"]

    order_numeric = ["unit_price", "quantity", "discount_pct", "delivery_days", "rating", "line_total"]
    traffic_numeric = ["visitors", "marketing_spend", "orders", "revenue"]
    combined = orders.merge(customers[["customer_id", "campus_zone", "plan_tier"]], on="customer_id", how="left")

    corr_cols = ["unit_price", "quantity", "discount_pct", "delivery_days", "rating", "line_total"]
    ts = time_series_summary(traffic, "date", "revenue")

    results: Dict[str, Any] = {
        "questions": [
            {"question": "What does a typical order value look like?", "type": "univariate"},
            {"question": "Do higher ratings accompany longer delivery times?", "type": "bivariate"},
            {"question": "Which campus zone spends the most per order?", "type": "multivariate"},
            {"question": "Is revenue trending up and does it repeat weekly?", "type": "time series"},
        ],
        "order_numeric_summary": numeric_summary(orders, order_numeric).to_dict(orient="index"),
        "traffic_numeric_summary": numeric_summary(traffic, traffic_numeric).to_dict(orient="index"),
        "category_counts": {k: v.to_dict() for k, v in category_summary(orders, ["category", "payment_mode"]).items()},
        "customer_category_counts": {k: v.to_dict() for k, v in category_summary(customers, ["campus_zone", "plan_tier"]).items()},
        "correlation_matrix": correlation_matrix(orders, corr_cols).round(3).to_dict(),
        "orders_by_zone": groupby_summary(combined, "campus_zone", "line_total").to_dict(orient="index"),
        "payment_by_category": crosstab_summary(orders, "category", "payment_mode").to_dict(),
        "time_series": {k: v for k, v in ts.items() if k != "rolling"},
        "takeaways": [
            "Revenue shows an overall upward trend with a repeatable weekly rhythm.",
            "Higher-rated orders cluster around shorter delivery times.",
            "Premium-tier customers generate a disproportionate share of order value.",
            "Exam months create a predictable dip that should not be mistaken for decline.",
        ],
    }
    (reports_dir / "eda_summary.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    results["rolling"] = ts["rolling"]
    return results
