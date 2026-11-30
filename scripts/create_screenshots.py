"""Generate screenshot-style PNG evidence from the JSON/CSV reports.

These images are used in the ZOSIMA PDF so the report contains visible
validation, experiment-tracking and reproducibility results without needing
external screen-capture software.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _text_panel(ax, title: str, lines: list[str], fontsize: int = 8) -> None:
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, weight="bold", color="#176b87", loc="left", pad=8)
    ax.text(
        0.01, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
        fontsize=fontsize, family="Consolas", color="#20303c",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f8fa", edgecolor="#c8d6de"),
    )


def create_screenshots(config: dict | None = None) -> str:
    cfg = config or load_config()
    reports = cfg["paths"]["reports_abs"]
    output = reports / "evidence_screenshots.png"

    validation = _read_json(reports / "validation_report.json")
    training = _read_json(reports / "training_summary.json")
    pipeline_summary = _read_json(reports / "pipeline_summary.json")
    manifest = _read_json(reports / "data_manifest.json")
    ethics = training.get("ethics_audit", {})
    target = training.get("target_meta", {})
    dask = _read_json(reports / "scalability_demo.json")

    check_lines = [f"validation_report.json  all_passed={validation.get('all_passed')}"]
    for dataset in validation.get("datasets", [])[:3]:
        check_lines.append(f"  {dataset.get('dataset')}: rows={dataset.get('rows')}")
        for chk in dataset.get("checks", [])[:6]:
            mark = "PASS" if chk.get("passed") else "FAIL"
            check_lines.append(f"    [{mark}] {chk.get('check')}: {chk.get('detail')}")
    if len(check_lines) > 22:
        check_lines = check_lines[:22] + ["    ... (see JSON for full output)"]

    exp_path = reports / "experiments.csv"
    if exp_path.exists():
        exp = pd.read_csv(exp_path)
        show_cols = [c for c in ["run_name", "accuracy", "precision", "recall", "f1", "roc_auc"] if c in exp.columns]
        exp_lines = ["experiments.csv / MLflow run summary", ""]
        exp_lines.append("  " + "  ".join(f"{c:>10}" for c in show_cols))
        for _, row in exp[show_cols].iterrows():
            exp_lines.append("  " + "  ".join(f"{str(row[c]):>10}" for c in show_cols))
        best = training.get("best_model", "-")
        metrics = training.get("best_metrics", {})
        exp_lines += ["", f"  best_model = {best}", "  " + ", ".join(f"{k}={v}" for k, v in metrics.items())]
    else:
        exp_lines = ["experiments.csv not found"]

    audit_lines = [
        "ethics_audit.json / target metadata",
        f"  all_passed = {ethics.get('all_passed')}",
        f"  leakage demo column = {target.get('leakage_column_added', 'future_order_flag')}",
        f"  leakage in final features = {ethics.get('leakage_columns_detected')}",
        f"  zero-based bar axes = {ethics.get('bar_axes_start_at_zero')}",
        f"  full time range shown = {ethics.get('full_time_range_shown')}",
        f"  one takeaway per chart = {ethics.get('one_sentence_takeaway_per_chart')}",
        "",
        f"  cutoff_date = {target.get('cutoff_date')}",
        f"  outcome_end = {target.get('outcome_end_date')}",
        f"  positive_rate = {target.get('positive_rate')}",
        "",
        f"pipeline_summary.json",
        f"  validation_passed = {pipeline_summary.get('validation_passed')}",
        f"  ethics_passed = {pipeline_summary.get('ethics_passed')}",
    ]

    manifest_lines = [
        "data_manifest.json / reproducibility",
        f"  seed = {manifest.get('seed')}   version = {manifest.get('version')}",
        f"  files tracked = {len(manifest.get('files', []))}",
        "",
        "scalability_demo.json",
        f"  engine = {dask.get('engine')}   rows = {dask.get('rows')}",
        f"  total_revenue = {dask.get('total_revenue')}",
        "",
        "git history: created locally with scripts/local_git_commit.py",
        "  (dulwich helper because the Git CLI was not preinstalled)",
    ]

    fig = plt.figure(figsize=(14, 10), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.25, wspace=0.18)
    _text_panel(fig.add_subplot(gs[0, 0]), "1. Schema validation output", check_lines, 7.4)
    _text_panel(fig.add_subplot(gs[0, 1]), "2. MLflow / experiment comparison", exp_lines, 8)
    _text_panel(fig.add_subplot(gs[1, 0]), "3. Ethics and target audit", audit_lines, 8)
    _text_panel(fig.add_subplot(gs[1, 1]), "4. Manifest, scalability and Git evidence", manifest_lines, 8)
    fig.suptitle("CampusMart Capstone — Result Screenshots", fontsize=16, weight="bold", color="#123f50", y=0.98)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output)


if __name__ == "__main__":
    print(create_screenshots())
