"""MLflow tracking with a graceful local-CSV fallback (Session 44)."""
from __future__ import annotations

import csv
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict

from src.config import ROOT


def setup_mlflow(config: Dict[str, Any]) -> bool:
    """Point MLflow at a local file store. Returns True when tracking is usable."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow

        store = ROOT / "mlruns"
        store.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(config["tracking"].get("tracking_uri", "sqlite:///mlflow.db"))
        mlflow.set_experiment(config["tracking"]["experiment_name"])
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] unavailable, using local CSV fallback: {exc}")
        return False


def run_context(available: bool, run_name: str):
    if not available:
        return nullcontext(None)
    import mlflow

    return mlflow.start_run(run_name=run_name)


def log_run(
    available: bool,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    model: Any | None = None,
) -> str:
    """Log params, metrics and optionally the fitted pipeline."""
    if not available:
        return "csv-fallback"
    import mlflow

    for key, value in params.items():
        mlflow.log_param(key, value)
    for key, value in metrics.items():
        mlflow.log_metric(key, float(value))
    if model is not None:
        try:
            mlflow.sklearn.log_model(model, artifact_path="model")
        except Exception:  # noqa: BLE001 - API differs across MLflow versions
            try:
                mlflow.sklearn.log_model(model, name="model")
            except Exception as exc:  # noqa: BLE001 - metrics still logged without model artifact
                print(f"[mlflow] model artifact skipped: {exc}")
    return mlflow.active_run().info.run_id


def export_runs_csv(rows: list[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("run_name,status\n", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
