"""Loaders for every data source taught in Unit 1 (Sessions 2-4)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import load_config


def load_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def load_excel(path: str | Path, sheet_name: str = "products") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sql(table: str, db_path: str | Path, query: str | None = None) -> pd.DataFrame:
    """Read from SQLite using pandas + SQLAlchemy-style connection string via sqlite3."""
    with sqlite3.connect(str(db_path)) as conn:
        if query:
            return pd.read_sql_query(query, conn)
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)


def fetch_api_customers(base_url: str, fallback_path: str | Path, timeout: int = 5) -> pd.DataFrame:
    """
    Call the local mock REST API with requests.get(), check status_code, then
    flatten the nested JSON with pd.json_normalize(). Falls back to the saved
    JSON snapshot if the mock server is not running.
    """
    import requests

    try:
        response = requests.get(f"{base_url}/customers", params={"page": 1, "per_page": 50}, timeout=timeout)
        if response.status_code == 200:
            payload = response.json()
            source = "local mock REST API"
        else:
            raise RuntimeError(f"HTTP {response.status_code}")
    except Exception as exc:  # noqa: BLE001 - graceful offline fallback is intentional
        payload = load_json(fallback_path)
        source = f"saved JSON snapshot (API unavailable: {exc})"

    flat = pd.json_normalize(
        payload,
        record_path="customers",
        meta=["page", "per_page", "total"],
        sep="_",
    )
    flat.attrs["source"] = source
    return flat


def load_all_sources(config: Dict[str, Any] | None = None, try_api: bool = False) -> Dict[str, Any]:
    """Return raw datasets from CSV, Excel, JSON, SQL and (optionally) REST API."""
    cfg = config or load_config()
    raw = cfg["paths"]["raw_abs"]
    db = raw / "campusmart.db"
    sources: Dict[str, Any] = {
        "customers_csv": load_csv(raw / "customers_raw.csv"),
        "orders_csv": load_csv(raw / "orders_raw.csv"),
        "traffic_csv": load_csv(raw / "daily_traffic_raw.csv"),
        "large_traffic_csv": load_csv(raw / "traffic_hourly_large.csv"),
        "products_excel": load_excel(raw / "products.xlsx", "products"),
        "categories_excel": load_excel(raw / "products.xlsx", "categories"),
        "api_json_snapshot": load_json(raw / "api_customers.json"),
        "customers_sql": load_sql("customers", db),
        "orders_sql": load_sql("orders", db, "SELECT * FROM orders WHERE unit_price > 0"),
    }
    if try_api:
        sources["api_customers"] = fetch_api_customers(
            cfg["api"]["base_url"], raw / "api_customers.json"
        )
    return sources


if __name__ == "__main__":
    data = load_all_sources(try_api=True)
    for key, value in data.items():
        if hasattr(value, "shape"):
            print(f"{key}: {value.shape}  source={getattr(value, 'attrs', {}).get('source', 'file')}")
        else:
            print(f"{key}: dict with {len(value)} keys")
