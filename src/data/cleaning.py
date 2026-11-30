"""Cleaning and transformation from Sessions 6 and 9."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.data.outliers import add_outlier_flags, cap_outliers
from src.data.versioning import save_versioned

REGION_MAP = {
    "North": "North Campus",
    "South": "South Campus",
    "East": "East Campus",
    "West": "West Campus",
}


def clean_customers(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    before = len(out)
    for col in ["campus_zone", "city", "plan_tier", "preferred_category"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip().str.title()

    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out.loc[(out["age"] < 15) | (out["age"] > 100), "age"] = np.nan
    out["age"] = out["age"].fillna(out["age"].median()).round().astype(int)
    out["loyalty_points"] = pd.to_numeric(out["loyalty_points"], errors="coerce").fillna(
        pd.to_numeric(out["loyalty_points"], errors="coerce").median()
    ).astype(int)

    out = out.drop_duplicates().reset_index(drop=True)
    out["signup_date"] = pd.to_datetime(out["signup_date"], errors="coerce")
    out["email"] = out["email"].astype(str).str.strip().str.lower()
    out["email_domain"] = out["email"].str.split("@").str[-1]
    out["campus_region"] = out["campus_zone"].map(REGION_MAP)
    return out, {"rows_before": before, "rows_after": len(out), "duplicates_removed": before - len(out)}


def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    before = len(out)
    for col in ["category", "payment_mode"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()
    # Product categories use title case; payment labels have their own casing.
    if "category" in out.columns:
        out["category"] = out["category"].str.title()
    if "payment_mode" in out.columns:
        out["payment_mode"] = out["payment_mode"].replace(
            {"Upi": "UPI", "Netbanking": "NetBanking"}
        )

    out["order_date"] = pd.to_datetime(out["order_date"], errors="coerce")
    for col in ["unit_price", "quantity", "discount_pct", "delivery_days", "rating", "returned_flag"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Domain rules from the schema: invalid values become missing, then grouped medians.
    out.loc[out["unit_price"] <= 0, "unit_price"] = np.nan
    out.loc[out["quantity"] <= 0, "quantity"] = np.nan
    out.loc[(out["discount_pct"] < 0) | (out["discount_pct"] > 100), "discount_pct"] = np.nan
    out.loc[(out["rating"] < 1) | (out["rating"] > 5), "rating"] = np.nan
    out["unit_price"] = out["unit_price"].fillna(out.groupby("category")["unit_price"].transform("median"))
    out["quantity"] = out["quantity"].fillna(out["quantity"].median()).round().astype(int)
    out["discount_pct"] = out["discount_pct"].fillna(out["discount_pct"].median())
    out["rating"] = out["rating"].fillna(out["rating"].median()).round().astype(int)
    out["delivery_days"] = out["delivery_days"].clip(lower=0, upper=30)
    out["returned_flag"] = out["returned_flag"].fillna(0).astype(int)

    out["line_total"] = (
        out["unit_price"] * out["quantity"] * (1 - out["discount_pct"] / 100)
    ).round(2)
    out["net_revenue"] = out["line_total"] * (1 - out["returned_flag"])
    out["order_month"] = out["order_date"].dt.to_period("M").astype(str)
    out["order_dow"] = out["order_date"].dt.dayofweek
    out["is_weekend_order"] = (out["order_dow"] >= 5).astype(int)

    out = out.drop_duplicates().sort_values("order_date").reset_index(drop=True)
    out, summary = add_outlier_flags(out, ["unit_price", "line_total", "delivery_days"])
    out["line_total_capped"] = cap_outliers(out["line_total"])
    return out, {
        "rows_before": before,
        "rows_after": len(out),
        "duplicates_removed": before - len(out),
        "outlier_summary": summary.to_dict(orient="records"),
    }


def clean_traffic(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    before = len(out)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.sort_values("date").reset_index(drop=True)
    for col in ["visitors", "marketing_spend", "orders", "revenue"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].interpolate(method="linear", limit_direction="both")
    out = out.drop_duplicates(subset=["date"]).reset_index(drop=True)
    out, summary = add_outlier_flags(out, ["visitors", "revenue"])
    out["revenue_capped"] = cap_outliers(out["revenue"])
    return out, {
        "rows_before": before,
        "rows_after": len(out),
        "outlier_summary": summary.to_dict(orient="records"),
    }


def clean_all(
    raw_frames: Dict[str, pd.DataFrame], config: Dict[str, Any]
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Clean all three main datasets and write versioned processed CSVs."""
    customers, log_c = clean_customers(raw_frames["customers_csv"])
    orders, log_o = clean_orders(raw_frames["orders_csv"])
    traffic, log_t = clean_traffic(raw_frames["traffic_csv"])

    seed = int(config["project"]["seed"])
    version = config["project"]["version"]
    folder = config["paths"]["processed_abs"]
    paths = {
        "customers": save_versioned(customers, "customers_clean", folder, seed, version),
        "orders": save_versioned(orders, "orders_clean", folder, seed, version),
        "traffic": save_versioned(traffic, "daily_traffic_clean", folder, seed, version),
    }
    log = {
        "customers": log_c,
        "orders": log_o,
        "daily_traffic": log_t,
        "processed_paths": {k: str(v) for k, v in paths.items()},
    }
    return {"customers": customers, "orders": orders, "daily_traffic": traffic}, log
