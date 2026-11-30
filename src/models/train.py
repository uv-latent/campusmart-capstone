"""Train, compare and track three models; export the best fitted pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectFromModel

from src.config import seed_everything
from src.features.build_features import build_customer_modelling_table, engineer_features
from src.models.feature_selection import embedded_selection, filter_selection, pca_projection, rfe_selection, tsne_projection
from src.models.pipelines import make_pipeline, make_preprocessor
from src.tracking.mlflow_utils import export_runs_csv, log_run, run_context, setup_mlflow
from src.viz.static_plots import plot_confusion_matrix
from src.viz.ethics_checks import audit_ethics

NUMERIC_FEATURES = [
    "age", "loyalty_points", "order_count", "total_spend_log", "total_spend_boxcox",
    "avg_order_value", "avg_rating", "avg_discount", "avg_delivery_days",
    "category_diversity", "return_rate", "days_since_last_order", "plan_tier_ordinal",
    "signup_year", "signup_month", "signup_dayofweek", "signup_is_weekend",
    "review_length", "review_word_count", "positive_word_count", "negative_word_count",
    "store_visitors_at_signup", "store_visitors_lag1", "store_visitors_rolling3",
    "store_visitors_rolling7", "signup_campaign_flag",
]
CATEGORICAL_FEATURES = ["campus_zone", "city", "preferred_category", "email_domain", "campus_region"]
DROP_COLUMNS = {
    "customer_id", "name", "email", "signup_date", "review_text", "total_spend",
    "future_order_flag", "outcome_orders", "outcome_spend", "is_high_value_next_30d",
}


def build_modelling_data(
    frames: Dict[str, pd.DataFrame], config: Dict[str, Any], reports_dir: str | Path
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Create the leakage-free modelling table and persist target metadata."""
    table, target_meta = build_customer_modelling_table(
        frames["orders"], frames["customers"], config
    )
    engineered, artifacts = engineer_features(table, frames["daily_traffic"], str(reports_dir))
    numeric = [c for c in NUMERIC_FEATURES if c in engineered.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in engineered.columns]
    feature_cols = numeric + categorical
    X = engineered[feature_cols].copy()
    y = engineered["is_high_value_next_30d"].astype(int)

    meta = {**target_meta, **artifacts, "numeric_features": numeric, "categorical_features": categorical}
    Path(reports_dir, "target_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return X, y, meta


def get_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def train_and_track(
    frames: Dict[str, pd.DataFrame], config: Dict[str, Any], reports_dir: str | Path,
    models_dir: str | Path, dashboards_dir: str | Path
) -> Dict[str, Any]:
    """Run three tracked experiments and serialize the best pipeline."""
    reports_dir, models_dir, dashboards_dir = Path(reports_dir), Path(models_dir), Path(dashboards_dir)
    for folder in (reports_dir, models_dir, dashboards_dir):
        folder.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"]["seed"])
    seed_everything(seed)

    X, y, meta = build_modelling_data(frames, config, reports_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(config["model"]["test_size"]), random_state=seed, stratify=y
    )

    selection = {
        "filter": filter_selection(X.assign(is_high_value_next_30d=y)),
        "rfe": rfe_selection(X, y, int(config["model"]["rfe_features"])),
        "embedded": embedded_selection(X, y),
    }
    pca_components, pca_meta = pca_projection(X, int(config["model"]["pca_components"]))
    _, tsne_meta = tsne_projection(X, int(config["model"]["tsne_perplexity"]))
    selection["pca"] = pca_meta
    selection["tsne"] = tsne_meta
    Path(reports_dir, "feature_selection.json").write_text(
        json.dumps(selection, indent=2, default=str), encoding="utf-8"
    )

    preprocessor = make_preprocessor(meta["numeric_features"], meta["categorical_features"])
    experiments = [
        {
            "name": "logreg_baseline",
            "estimator": LogisticRegression(
                solver="liblinear", max_iter=5000, class_weight="balanced", random_state=seed
            ),
            "smote_k": None,
        },
        {
            "name": "rf_smote",
            "estimator": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
            "smote_k": int(config["model"]["smote_k_neighbors"]),
        },
        {
            "name": "rf_embedded_selection",
            "estimator": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1),
            "smote_k": int(config["model"]["smote_k_neighbors"]),
            "selector": SelectFromModel(
                RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=-1), threshold="median"
            ),
        },
    ]

    mlflow_ok = setup_mlflow(config)
    rows: list[Dict[str, Any]] = []
    fitted: Dict[str, Any] = {}
    metric_rows: Dict[str, Dict[str, float]] = {}

    for exp in experiments:
        steps = [("prep", preprocessor)]
        if exp["smote_k"]:
            from imblearn.over_sampling import SMOTE

            steps.append(("smote", SMOTE(k_neighbors=exp["smote_k"], random_state=seed)))
        if "selector" in exp:
            steps.append(("select", exp["selector"]))
        steps.append(("model", exp["estimator"]))
        from imblearn.pipeline import Pipeline

        pipe = Pipeline(steps)
        with run_context(mlflow_ok, exp["name"]):
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            prob = pipe.predict_proba(X_test)[:, 1]
            metrics = get_metrics(y_test, pred, prob)
            params = {
                "model": exp["name"],
                "seed": seed,
                "test_size": config["model"]["test_size"],
                "smote_k": exp["smote_k"] or 0,
                "n_train": len(X_train),
                "n_features": X.shape[1],
            }
            run_id = log_run(mlflow_ok, params, metrics, model=pipe)
            fitted[exp["name"]] = pipe
            metric_rows[exp["name"]] = metrics
            rows.append({"run_name": exp["name"], "run_id": run_id, **params, **metrics})
            print(f"[train] {exp['name']}: F1={metrics['f1']}, ROC-AUC={metrics['roc_auc']}")

    best_name = max(metric_rows, key=lambda k: metric_rows[k]["f1"])
    best_pipe = fitted[best_name]
    best_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    cm_path = plot_confusion_matrix(cm, ["Not high-value", "High-value"], reports_dir / "confusion_matrix.png")

    pipeline_path = models_dir / "campusmart_high_value_pipeline.joblib"
    joblib.dump(best_pipe, pipeline_path)
    export_runs_csv(rows, reports_dir / "experiments.csv")

    ethics = audit_ethics(
        X.columns.tolist(), frames["daily_traffic"], takeaway_count=4,
        output_path=reports_dir / "ethics_audit.json",
    )
    summary = {
        "best_model": best_name,
        "best_metrics": metric_rows[best_name],
        "all_metrics": metric_rows,
        "pipeline_path": str(pipeline_path),
        "confusion_matrix": str(cm_path),
        "selection": selection,
        "mlflow_enabled": mlflow_ok,
        "ethics_audit": ethics,
        "target_meta": meta,
    }
    Path(reports_dir, "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
