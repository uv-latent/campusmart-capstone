"""Customer-level feature engineering from Sessions 25, 28-30."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.features.text_features import lexical_features

TIER_ORDER = {"Basic": 0, "Standard": 1, "Premium": 2}


def build_customer_modelling_table(
    orders: pd.DataFrame, customers: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build one row per customer using ONLY pre-cutoff behaviour.
    The outcome window is used solely to derive the label and is never a feature.
    """
    cutoff = pd.Timestamp(config["data"]["cutoff_date"])
    outcome_end = pd.Timestamp(config["data"]["outcome_end_date"])
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    pre = orders[orders["order_date"] <= cutoff].copy()
    outcome = orders[(orders["order_date"] > cutoff) & (orders["order_date"] <= outcome_end)].copy()

    pre_agg = pre.groupby("customer_id").agg(
        order_count=("order_id", "count"),
        total_spend=("line_total", "sum"),
        avg_order_value=("line_total", "mean"),
        avg_rating=("rating", "mean"),
        avg_discount=("discount_pct", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        category_diversity=("category", "nunique"),
        return_rate=("returned_flag", "mean"),
        last_order_date=("order_date", "max"),
        review_text=("review_text", lambda s: " ".join(s.astype(str))),
    )
    pre_agg["days_since_last_order"] = (cutoff - pre_agg["last_order_date"]).dt.days
    pre_agg = pre_agg.drop(columns=["last_order_date"])

    out_agg = outcome.groupby("customer_id").agg(
        outcome_orders=("order_id", "count"),
        outcome_spend=("line_total", "sum"),
    )
    base = customers.drop_duplicates("customer_id").set_index("customer_id")
    table = base.join(pre_agg, how="left").join(out_agg, how="left")
    table["order_count"] = table["order_count"].fillna(0)
    table["total_spend"] = table["total_spend"].fillna(0)
    table["avg_order_value"] = table["avg_order_value"].fillna(0)
    table["avg_rating"] = table["avg_rating"].fillna(table["avg_rating"].median())
    table["avg_discount"] = table["avg_discount"].fillna(0)
    table["avg_delivery_days"] = table["avg_delivery_days"].fillna(table["avg_delivery_days"].median())
    table["category_diversity"] = table["category_diversity"].fillna(0)
    table["return_rate"] = table["return_rate"].fillna(0)
    table["days_since_last_order"] = table["days_since_last_order"].fillna((outcome_end - cutoff).days)
    table["outcome_orders"] = table["outcome_orders"].fillna(0)
    table["outcome_spend"] = table["outcome_spend"].fillna(0)

    spend_threshold = float(table["outcome_spend"].quantile(0.82))
    label = (table["outcome_spend"] >= spend_threshold).astype(int)
    table["is_high_value_next_30d"] = label

    # Deliberate leakage trap for the ethics audit; removed before modelling.
    table["future_order_flag"] = (table["outcome_orders"] > 0).astype(int)

    meta = {
        "cutoff_date": str(cutoff.date()),
        "outcome_end_date": str(outcome_end.date()),
        "spend_threshold": round(spend_threshold, 2),
        "positive_rate": round(float(label.mean()), 4),
        "customers": int(len(table)),
        "leakage_column_added": "future_order_flag",
    }
    return table.reset_index(), meta


def engineer_features(
    table: pd.DataFrame, traffic: pd.DataFrame, reports_dir: str | None = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply encoding, scaling-safe transforms, datetime and traffic features."""
    out = table.copy()
    artifacts: Dict[str, Any] = {}

    out["plan_tier_ordinal"] = out["plan_tier"].map(TIER_ORDER).astype(int)
    out["total_spend_log"] = np.log1p(out["total_spend"].clip(lower=0))
    positive = out["total_spend"].clip(lower=0.01)
    transformed, lam = stats.boxcox(positive)
    out["total_spend_boxcox"] = transformed
    artifacts["boxcox_lambda"] = round(float(lam), 4)

    signup = pd.to_datetime(out["signup_date"], errors="coerce")
    out["signup_year"] = signup.dt.year
    out["signup_month"] = signup.dt.month
    out["signup_dayofweek"] = signup.dt.dayofweek
    out["signup_is_weekend"] = (signup.dt.dayofweek >= 5).astype(int)

    text = lexical_features(out.get("review_text", pd.Series("", index=out.index)))
    out = pd.concat([out, text], axis=1)

    traffic = traffic.copy()
    traffic["date"] = pd.to_datetime(traffic["date"])
    traffic = traffic.sort_values("date").reset_index(drop=True)
    traffic["visitors_lag1"] = traffic["visitors"].shift(1)
    traffic["visitors_rolling3"] = traffic["visitors"].rolling(3).mean()
    traffic["visitors_rolling7"] = traffic["visitors"].rolling(7).mean()
    traffic_small = traffic[
        ["date", "visitors", "visitors_lag1", "visitors_rolling3", "visitors_rolling7", "campaign_flag"]
    ].rename(
        columns={
            "visitors": "store_visitors_at_signup",
            "visitors_lag1": "store_visitors_lag1",
            "visitors_rolling3": "store_visitors_rolling3",
            "visitors_rolling7": "store_visitors_rolling7",
            "campaign_flag": "signup_campaign_flag",
        }
    )
    out = out.merge(traffic_small, left_on=signup.dt.normalize(), right_on="date", how="left")
    out = out.drop(columns=["date"], errors="ignore")

    artifacts["engineered_columns"] = [
        c for c in out.columns if c not in table.columns
    ]
    if reports_dir:
        pd.DataFrame([artifacts]).to_json(
            f"{reports_dir}/feature_artifacts.json", orient="records", indent=2
        )
    return out, artifacts


def manual_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Demonstration of one-hot and label encoding (Session 26)."""
    out = df.copy()
    out["plan_tier_label"] = out["plan_tier"].map(TIER_ORDER)
    dummies = pd.get_dummies(
        out[["campus_zone", "preferred_category"]],
        columns=["campus_zone", "preferred_category"],
        drop_first=True,
        dtype=int,
    )
    return pd.concat([out.drop(columns=["campus_zone", "preferred_category"]), dummies], axis=1)
