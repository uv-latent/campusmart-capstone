"""Automated evidence checks for the capstone workflow."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config
from src.data.cleaning import clean_all, clean_customers
from src.data.generate_synthetic import generate_customers
from src.data.loaders import load_all_sources
from src.data.outliers import flag_iqr
from src.data.validation import validate_all
from src.viz.ethics_checks import audit_ethics


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_synthetic_generator_is_deterministic(cfg):
    kwargs = dict(
        n=60,
        start=cfg["data"]["start_date"],
        cutoff=cfg["data"]["cutoff_date"],
    )
    a = generate_customers(np.random.default_rng(42), **kwargs)
    b = generate_customers(np.random.default_rng(42), **kwargs)
    pd.testing.assert_frame_equal(a, b)


def test_raw_artifacts_exist(cfg):
    raw = cfg["paths"]["raw_abs"]
    for name in ["customers_raw.csv", "orders_raw.csv", "daily_traffic_raw.csv",
                 "traffic_hourly_large.csv", "products.xlsx", "api_customers.json", "campusmart.db"]:
        assert (raw / name).exists(), name


def test_cleaning_rules(cfg):
    raw = load_all_sources(cfg, try_api=False)
    clean_cust, log = clean_customers(raw["customers_csv"])
    assert clean_cust["customer_id"].is_unique
    assert clean_cust["age"].between(15, 100).all()
    assert clean_cust["campus_zone"].isin(["North", "South", "East", "West"]).all()
    assert log["duplicates_removed"] >= 0


def test_validation_gate_passes(cfg):
    raw = load_all_sources(cfg, try_api=False)
    frames, _ = clean_all(raw, cfg)
    result = validate_all(frames)
    assert result["all_passed"] is True


def test_iqr_detects_extreme_value():
    series = pd.Series([10, 11, 10, 12, 11, 10, 500])
    assert bool(flag_iqr(series).iloc[-1]) is True


def test_leakage_audit_flags_forbidden_column():
    audit = audit_ethics(["age", "future_order_flag"], pd.DataFrame(), takeaway_count=4)
    assert "future_order_flag" in audit["leakage_columns_detected"]


def test_pipeline_export_and_reload(cfg):
    pipe_path = ROOT / "models" / "campusmart_high_value_pipeline.joblib"
    assert pipe_path.exists()
    import joblib

    pipe = joblib.load(pipe_path)
    summary = json.loads((ROOT / "reports" / "training_summary.json").read_text(encoding="utf-8"))
    numeric = summary["target_meta"]["numeric_features"]
    categorical = summary["target_meta"]["categorical_features"]
    features = pd.read_csv(ROOT / "data" / "processed" / f"customer_features_{cfg['project']['version']}_seed{cfg['project']['seed']}.csv")
    sample = features[numeric + categorical].head(3)
    preds = pipe.predict(sample)
    assert len(preds) == 3


def test_reports_and_dashboards_exist():
    for rel in [
        "reports/validation_report.json",
        "reports/eda_summary.json",
        "reports/experiments.csv",
        "reports/data_manifest.json",
        "reports/profile.html",
        "reports/confusion_matrix.png",
        "reports/evidence_screenshots.png",
        "reports/multimedia_features.json",
        "reports/synthetic_thumbnail.png",
        "dashboards/campusmart_dashboard.html",
        "dashboards/campusmart_dashboard_preview.png",
        "docs/CAPSTONE_REPORT.pdf",
    ]:
        assert (ROOT / rel).exists(), rel


def test_experiment_log_nonempty():
    path = ROOT / "reports" / "experiments.csv"
    df = pd.read_csv(path)
    assert len(df) >= 3
    assert {"f1", "roc_auc", "run_name"}.issubset(df.columns)
