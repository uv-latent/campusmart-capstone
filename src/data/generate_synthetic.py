"""
Deterministic synthetic data generator for the CampusMart capstone.

No real or external data is used. Every row is created locally from a fixed seed.
Run: python src/data/generate_synthetic.py
"""
from __future__ import annotations

import json
import sqlite3
from calendar import monthrange
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import load_config, seed_everything

CATEGORIES = ["Stationery", "Snacks", "Electronics", "Books", "Merch", "Beverages"]
ZONES = ["North", "South", "East", "West"]
TIERS = ["Basic", "Standard", "Premium"]
CITIES = ["Delhi", "Mumbai", "Pune", "Bangalore", "Chennai"]
PAYMENTS = ["UPI", "Card", "Cash", "NetBanking"]
POSITIVE_WORDS = ["great", "fast", "lovely", "useful", "good", "happy", "perfect"]
NEGATIVE_WORDS = ["late", "broken", "slow", "poor", "bad", "missing", "disappointed"]


def _review_text(rng: np.random.Generator, category: str, rating: int) -> str:
    pool = POSITIVE_WORDS if rating >= 4 else NEGATIVE_WORDS if rating <= 2 else ["okay", "fine", "average"]
    first = rng.choice(pool)
    second = rng.choice(pool)
    return f"{first} {category.lower()} order, {second} overall experience"


def generate_customers(rng: np.random.Generator, n: int, start: str, cutoff: str) -> pd.DataFrame:
    """Generate customers with intentionally messy fields."""
    start_ts = pd.Timestamp(start)
    cutoff_ts = pd.Timestamp(cutoff)
    span_days = max((cutoff_ts - start_ts).days - 30, 30)

    ages = rng.integers(17, 36, size=n)
    zones = rng.choice(ZONES, size=n, p=[0.30, 0.28, 0.22, 0.20])
    tiers = rng.choice(TIERS, size=n, p=[0.50, 0.35, 0.15])
    cities = rng.choice(CITIES, size=n, p=[0.35, 0.25, 0.18, 0.12, 0.10])
    categories = rng.choice(CATEGORIES, size=n)
    signup_offsets = rng.integers(0, span_days, size=n)
    signup_dates = start_ts + pd.to_timedelta(signup_offsets, unit="D")

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],
            "name": [f"Student {i:04d}" for i in range(1, n + 1)],
            "age": ages,
            "campus_zone": zones,
            "city": cities,
            "plan_tier": tiers,
            "preferred_category": categories,
            "signup_date": signup_dates.date.astype(str),
            "loyalty_points": rng.integers(0, 5000, size=n),
        }
    )
    df["email"] = (
        df["customer_id"].str.lower()
        + "@"
        + df["campus_zone"].str.lower()
        + ".campusmart.example"
    )

    # Injected quality issues (Session 1 GIGO / Sessions 5-6 cleaning evidence).
    miss_age = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[miss_age, "age"] = np.nan
    messy_zone = rng.choice(n, size=int(n * 0.03), replace=False)
    df.loc[messy_zone, "campus_zone"] = df.loc[messy_zone, "campus_zone"].apply(
        lambda z: " " + z.lower() + " "
    )
    invalid_age = rng.choice(n, size=2, replace=False)
    df.loc[invalid_age, "age"] = -5
    dup_rows = df.sample(n=int(n * 0.015), random_state=int(rng.integers(1e6)))
    df = pd.concat([df, dup_rows], ignore_index=True).sample(
        frac=1, random_state=int(rng.integers(1e6))
    ).reset_index(drop=True)
    return df


def generate_orders(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    n: int,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Generate transactions across observation and outcome windows."""
    base = customers.drop_duplicates("customer_id").copy()
    tier_weights = base["plan_tier"].map({"Basic": 1.0, "Standard": 1.8, "Premium": 3.0}).fillna(1.0).to_numpy()
    probs = tier_weights / tier_weights.sum()
    cust_idx = rng.choice(len(base), size=n, p=probs)
    picked = base.iloc[cust_idx].reset_index(drop=True)

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    span = max((end_ts - start_ts).days, 1)
    order_offsets = rng.integers(0, span + 1, size=n)
    order_dates = start_ts + pd.to_timedelta(order_offsets, unit="D")

    categories = rng.choice(CATEGORIES, size=n, p=[0.20, 0.24, 0.10, 0.14, 0.12, 0.20])
    base_price = {
        "Stationery": 120, "Snacks": 80, "Electronics": 1800,
        "Books": 350, "Merch": 550, "Beverages": 60,
    }
    prices = np.array([base_price[c] for c in categories], dtype=float)
    unit_price = np.round(prices * rng.lognormal(mean=0.0, sigma=0.28, size=n), 2)
    quantity = rng.integers(1, 6, size=n)
    discount = rng.choice([0, 5, 10, 15, 20], size=n, p=[0.40, 0.25, 0.20, 0.10, 0.05])
    payment = rng.choice(PAYMENTS, size=n, p=[0.50, 0.25, 0.15, 0.10])
    rating = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.04, 0.06, 0.15, 0.40, 0.35])
    delivery_days = rng.integers(1, 6, size=n) + (rating <= 2).astype(int)

    df = pd.DataFrame(
        {
            "order_id": [f"O{i:06d}" for i in range(1, n + 1)],
            "customer_id": picked["customer_id"].to_numpy(),
            "order_date": order_dates.date.astype(str),
            "category": categories,
            "unit_price": unit_price,
            "quantity": quantity,
            "discount_pct": discount,
            "payment_mode": payment,
            "delivery_days": delivery_days,
            "rating": rating,
            "review_text": [_review_text(rng, c, int(r)) for c, r in zip(categories, rating)],
            "returned_flag": rng.binomial(1, 0.04, size=n),
        }
    )
    df["line_total"] = np.round(df["unit_price"] * df["quantity"] * (1 - df["discount_pct"] / 100), 2)

    # Injected quality issues.
    miss_rating = rng.choice(n, size=int(n * 0.01), replace=False)
    df.loc[miss_rating, "rating"] = np.nan
    neg_price = rng.choice(n, size=3, replace=False)
    df.loc[neg_price, "unit_price"] = -25.0
    bad_discount = rng.choice(n, size=2, replace=False)
    df.loc[bad_discount, "discount_pct"] = 150
    zero_qty = rng.choice(n, size=2, replace=False)
    df.loc[zero_qty, "quantity"] = 0
    slow_delivery = rng.choice(n, size=5, replace=False)
    df.loc[slow_delivery, "delivery_days"] = rng.integers(18, 35, size=5)
    dup = df.sample(n=int(n * 0.01), random_state=int(rng.integers(1e6)))
    df = pd.concat([df, dup], ignore_index=True).sample(
        frac=1, random_state=int(rng.integers(1e6))
    ).reset_index(drop=True)
    return df


def generate_traffic(rng: np.random.Generator, start: str, end: str) -> pd.DataFrame:
    """Generate daily traffic with trend, weekly seasonality, exam dips and spikes."""
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    dow = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy()

    visitors = (
        800
        + 0.85 * t
        + 90 * np.sin(2 * np.pi * t / 7)
        - 110 * (dow >= 5)
        - 150 * np.isin(month, [5, 12])
        + rng.normal(0, 45, size=len(dates))
    )
    visitors = np.clip(visitors, 250, None)
    campaign = np.zeros(len(dates))
    campaign[rng.choice(len(dates), size=18, replace=False)] = 1
    marketing_spend = 180 + 0.22 * visitors + 250 * campaign + rng.normal(0, 20, size=len(dates))
    orders = rng.poisson(np.clip(visitors * 0.055 * (1 + 0.35 * campaign), 1, None))
    revenue = orders * rng.normal(260, 35, size=len(dates)) + rng.normal(0, 800, size=len(dates))

    df = pd.DataFrame(
        {
            "date": dates.date.astype(str),
            "visitors": np.round(visitors).astype(int),
            "marketing_spend": np.round(np.clip(marketing_spend, 50, None), 2),
            "campaign_flag": campaign.astype(int),
            "exam_period_flag": np.isin(month, [5, 12]).astype(int),
            "weekend_flag": (dow >= 5).astype(int),
            "orders": orders,
            "revenue": np.round(np.clip(revenue, 0, None), 2),
        }
    )
    spikes = rng.choice(len(df), size=3, replace=False)
    df.loc[spikes, "revenue"] *= 6  # deliberate outliers for IQR / z-score evidence
    return df


def generate_large_traffic(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    """A larger synthetic file for the Dask scalability demonstration."""
    dates = pd.date_range("2024-01-01", periods=rows, freq="h")
    visitors = 500 + 60 * np.sin(2 * np.pi * np.arange(rows) / 24) + rng.normal(0, 35, rows)
    revenue = visitors * rng.normal(3.2, 0.4, rows)
    return pd.DataFrame(
        {
            "timestamp": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "store_id": rng.choice(["North", "South", "East", "West"], size=rows),
            "visitors": np.round(np.clip(visitors, 50, None)).astype(int),
            "revenue": np.round(np.clip(revenue, 0, None), 2),
        }
    )


def generate_products(rng: np.random.Generator) -> Dict[str, pd.DataFrame]:
    names = {
        "Stationery": ["Notebook", "Pen Pack", "Sticky Notes"],
        "Snacks": ["Chips", "Energy Bar", "Cookies"],
        "Electronics": ["USB Hub", "Earbuds", "Lamp"],
        "Books": ["Algebra Guide", "Atlas", "Story Book"],
        "Merch": ["Hoodie", "Mug", "Tote Bag"],
        "Beverages": ["Tea", "Coffee", "Juice"],
    }
    rows = []
    pid = 1
    for cat, items in names.items():
        for item in items:
            rows.append(
                {
                    "product_id": f"P{pid:03d}",
                    "product_name": item,
                    "category": cat,
                    "unit_price": round(float(rng.uniform(40, 900)), 2),
                    "stock": int(rng.integers(10, 500)),
                    "supplier": rng.choice(["CampusCo", "StudyMart", "LocalVendor"]),
                }
            )
            pid += 1
    products = pd.DataFrame(rows)
    categories = (
        products.groupby("category", as_index=False)
        .agg(avg_price=("unit_price", "mean"), total_stock=("stock", "sum"))
        .assign(margin_pct=lambda d: np.round(rng.uniform(12, 35, len(d)), 1),
                lead_time_days=lambda d: rng.integers(2, 12, len(d)))
    )
    return {"products": products, "categories": categories}


def generate_api_payload(customers: pd.DataFrame, n: int = 50) -> Dict[str, Any]:
    """Nested JSON shaped like a typical REST response for json_normalize()."""
    unique = customers.drop_duplicates("customer_id").head(n)
    records = []
    for row in unique.itertuples(index=False):
        records.append(
            {
                "id": row.customer_id,
                "profile": {"name": row.name, "age": row.age, "email": row.email},
                "location": {"zone": row.campus_zone, "city": row.city},
                "loyalty": {"tier": row.plan_tier, "points": int(row.loyalty_points)},
            }
        )
    return {"page": 1, "per_page": n, "total": len(unique), "customers": records}


def _write_sqlite(path: Path, tables: Dict[str, pd.DataFrame]) -> None:
    with sqlite3.connect(path) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id)"
        )
        conn.commit()


def generate_all(config: Dict[str, Any] | None = None) -> Dict[str, str]:
    """Generate every raw artifact and return a mapping of artifact names to paths."""
    cfg = config or load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    raw: Path = cfg["paths"]["raw_abs"]
    raw.mkdir(parents=True, exist_ok=True)
    start = cfg["data"]["start_date"]
    cutoff = cfg["data"]["cutoff_date"]
    end = cfg["data"]["outcome_end_date"]

    customers = generate_customers(rng, int(cfg["data"]["n_customers"]), start, cutoff)
    orders = generate_orders(rng, customers, int(cfg["data"]["n_orders"]), start, end)
    traffic = generate_traffic(rng, start, end)
    large = generate_large_traffic(rng, int(cfg["data"]["large_traffic_rows"]))
    products = generate_products(rng)

    outputs = {
        "customers": raw / "customers_raw.csv",
        "orders": raw / "orders_raw.csv",
        "traffic": raw / "daily_traffic_raw.csv",
        "large_traffic": raw / "traffic_hourly_large.csv",
        "products": raw / "products.xlsx",
        "api": raw / "api_customers.json",
        "database": raw / "campusmart.db",
    }
    customers.to_csv(outputs["customers"], index=False)
    orders.to_csv(outputs["orders"], index=False)
    traffic.to_csv(outputs["traffic"], index=False)
    large.to_csv(outputs["large_traffic"], index=False)
    with pd.ExcelWriter(outputs["products"], engine="openpyxl") as writer:
        for sheet, frame in products.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    outputs["api"].write_text(
        json.dumps(generate_api_payload(customers), indent=2), encoding="utf-8"
    )
    _write_sqlite(
        outputs["database"],
        {
            "customers": customers,
            "orders": orders,
            "daily_traffic": traffic,
            "products": products["products"],
        },
    )
    return {k: str(v) for k, v in outputs.items()}


if __name__ == "__main__":
    result = generate_all()
    for key, value in result.items():
        print(f"{key}: {value}")
