"""Reload the serialized pipeline and score unseen customers (Session 43)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd


def load_pipeline(path: str | Path = "models/campusmart_high_value_pipeline.joblib"):
    return joblib.load(path)


def predict_new(pipeline: Any, rows: List[Dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    probs = pipeline.predict_proba(frame)[:, 1]
    preds = pipeline.predict(frame)
    return frame.assign(prediction=preds, probability=probs.round(4))


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    pipe = load_pipeline(
        cfg["paths"]["models_abs"] / "campusmart_high_value_pipeline.joblib"
    )
    example = [
        {
            "age": 21, "loyalty_points": 1200, "order_count": 12, "total_spend_log": 8.2,
            "total_spend_boxcox": 3.1, "avg_order_value": 850, "avg_rating": 5,
            "avg_discount": 10, "avg_delivery_days": 2, "category_diversity": 5,
            "return_rate": 0.0, "days_since_last_order": 5, "plan_tier_ordinal": 2,
            "signup_year": 2025, "signup_month": 8, "signup_dayofweek": 2,
            "signup_is_weekend": 0, "review_length": 42, "review_word_count": 8,
            "positive_word_count": 2, "negative_word_count": 0,
            "store_visitors_at_signup": 900, "store_visitors_lag1": 890,
            "store_visitors_rolling3": 895, "store_visitors_rolling7": 880,
            "signup_campaign_flag": 0, "campus_zone": "North", "city": "Delhi",
            "preferred_category": "Snacks", "email_domain": "north.campusmart.example",
            "campus_region": "North Campus",
        }
    ]
    print(predict_new(pipe, example).to_string(index=False))
