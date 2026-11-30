"""Schema-driven data quality validation (Session 7)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

SCHEMAS: Dict[str, Dict[str, Any]] = {
    "customers": {
        "required": ["customer_id", "age", "campus_zone", "city", "plan_tier", "signup_date", "email"],
        "numeric_ranges": {"age": (15, 100), "loyalty_points": (0, 100000)},
        "categories": {
            "campus_zone": ["North", "South", "East", "West"],
            "city": ["Delhi", "Mumbai", "Pune", "Bangalore", "Chennai"],
            "plan_tier": ["Basic", "Standard", "Premium"],
        },
        "unique_keys": ["customer_id"],
        "date_columns": ["signup_date"],
        "email_columns": ["email"],
    },
    "orders": {
        "required": ["order_id", "customer_id", "order_date", "category", "unit_price", "quantity", "discount_pct", "rating"],
        "numeric_ranges": {
            "unit_price": (0, 50000),
            "quantity": (1, 20),
            "discount_pct": (0, 100),
            "rating": (1, 5),
            "delivery_days": (0, 30),
        },
        "categories": {
            "category": ["Stationery", "Snacks", "Electronics", "Books", "Merch", "Beverages"],
            "payment_mode": ["UPI", "Card", "Cash", "NetBanking"],
        },
        "unique_keys": ["order_id"],
        "date_columns": ["order_date"],
    },
    "daily_traffic": {
        "required": ["date", "visitors", "marketing_spend", "orders", "revenue"],
        "numeric_ranges": {"visitors": (0, 100000), "marketing_spend": (0, None), "orders": (0, None), "revenue": (0, None)},
        "categories": {},
        "unique_keys": ["date"],
        "date_columns": ["date"],
    },
}


def validate_dataset(df: pd.DataFrame, schema: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Run type, range, category, required-field, uniqueness and timeliness checks."""
    checks = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    missing_cols = [c for c in schema["required"] if c not in df.columns]
    add("required_columns", not missing_cols, f"missing={missing_cols}")

    null_total = int(df[schema["required"]].isnull().sum().sum()) if not missing_cols else -1
    add("no_missing_required", null_total == 0, f"missing_cells={null_total}")

    for col, (low, high) in schema.get("numeric_ranges", {}).items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        ok = values.between(low, high if high is not None else values.max()).all()
        bad = int((~values.between(low, high if high is not None else values.max())).sum())
        add(f"range:{col}", bool(ok), f"out_of_range_rows={bad}")

    for col, allowed in schema.get("categories", {}).items():
        if col in df.columns:
            bad = int((~df[col].isin(allowed)).sum())
            add(f"category:{col}", bad == 0, f"invalid_rows={bad}")

    for col in schema.get("unique_keys", []):
        if col in df.columns:
            dup = int(df[col].duplicated().sum())
            add(f"unique:{col}", dup == 0, f"duplicates={dup}")

    for col in schema.get("date_columns", []):
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            add(f"parseable_date:{col}", parsed.notna().all(), f"unparseable={int(parsed.isna().sum())}")

    for col in schema.get("email_columns", []):
        if col in df.columns:
            bad = int((~df[col].astype(str).str.contains("@")).sum())
            add(f"email_format:{col}", bad == 0, f"invalid={bad}")

    passed = all(c["passed"] for c in checks)
    return {"dataset": name, "passed": passed, "rows": len(df), "checks": checks}


def validate_all(frames: Dict[str, pd.DataFrame], output_path: str | Path | None = None) -> Dict[str, Any]:
    mapping = {"customers": "customers", "orders": "orders", "daily_traffic": "daily_traffic"}
    results = []
    for key, schema_name in mapping.items():
        if key in frames:
            results.append(validate_dataset(frames[key], SCHEMAS[schema_name], key))
    payload = {
        "all_passed": all(r["passed"] for r in results),
        "datasets": results,
        "dimensions": ["accuracy", "completeness", "consistency", "validity", "uniqueness", "timeliness"],
    }
    if output_path:
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
