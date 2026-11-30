"""
End-to-end production-style pipeline for the CampusMart capstone.

Usage: python scripts/run_pipeline.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.cleaning import clean_all  # noqa: E402
from src.data.generate_synthetic import generate_all  # noqa: E402
from src.data.loaders import load_all_sources  # noqa: E402
from src.data.validation import validate_all  # noqa: E402
from src.data.versioning import create_manifest, write_metadata  # noqa: E402
from src.eda.analysis import run_eda  # noqa: E402
from src.eda.profiling import build_profile  # noqa: E402
from src.features.build_features import build_customer_modelling_table, engineer_features  # noqa: E402
from src.features.multimedia_demo import run_multimedia_demo  # noqa: E402
from src.models.train import train_and_track  # noqa: E402
from src.scale.dask_demo import run_dask_demo  # noqa: E402
from src.scale.pyspark_notes import write_pyspark_notes  # noqa: E402
from scripts.create_screenshots import create_screenshots  # noqa: E402
from src.viz.dashboard import build_dashboard  # noqa: E402
from src.viz.ethics_checks import audit_ethics  # noqa: E402
from src.viz.static_plots import generate_all_static  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("campusmart")


def stage(name: str) -> None:
    log.info("[%s] starting", name)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    version = cfg["project"]["version"]
    reports = cfg["paths"]["reports_abs"]
    dashboards = cfg["paths"]["dashboards_abs"]
    processed = cfg["paths"]["processed_abs"]
    raw = cfg["paths"]["raw_abs"]

    stage("generate")
    generated = generate_all(cfg)

    stage("load")
    raw_frames = load_all_sources(cfg, try_api=False)

    stage("clean")
    frames, clean_log = clean_all(raw_frames, cfg)
    write_metadata(reports / "cleaning_log.json", clean_log)

    stage("validate")
    validation = validate_all(frames, reports / "validation_report.json")
    if not validation["all_passed"]:
        failed = [c for d in validation["datasets"] for c in d["checks"] if not c["passed"]]
        raise SystemExit(f"Validation gate failed: {failed[:5]}")
    log.info("[validate] all schema checks passed")

    stage("profile-and-eda")
    profile_engine = build_profile(frames, reports / "profile.html")
    eda = run_eda(frames, reports)

    stage("visualize")
    images = generate_all_static(frames, dashboards)
    dashboard = build_dashboard(frames, dashboards / "campusmart_dashboard.html")

    stage("features")
    table, target_meta = build_customer_modelling_table(frames["orders"], frames["customers"], cfg)
    engineered, _ = engineer_features(table, frames["daily_traffic"], str(reports))
    engineered.to_csv(processed / f"customer_features_{version}_seed{seed}.csv", index=False)
    multimedia = run_multimedia_demo(reports, seed)

    stage("train-and-track")
    training = train_and_track(frames, cfg, reports, cfg["paths"]["models_abs"], dashboards)

    stage("scale-notes")
    dask_result = run_dask_demo(cfg, reports)
    pyspark_note = write_pyspark_notes(cfg, reports)

    stage("versioning")
    manifest = create_manifest(
        list(generated.values()) + list(processed.glob("*.csv")) + [dashboards / "campusmart_dashboard.html"],
        seed,
        version,
    )
    write_metadata(reports / "data_manifest.json", manifest)

    stage("evidence-screenshots")
    screenshot_path = create_screenshots(cfg)

    summary = {
        "project": cfg["project"]["name"],
        "seed": seed,
        "version": version,
        "profile_engine": profile_engine,
        "validation_passed": validation["all_passed"],
        "best_model": training["best_model"],
        "best_metrics": training["best_metrics"],
        "target": target_meta,
        "ethics_passed": training["ethics_audit"]["all_passed"],
        "leakage_columns_detected": training["ethics_audit"]["leakage_columns_detected"],
        "dashboard_takeaways": dashboard["takeaways"],
        "static_images": images,
        "evidence_screenshots": screenshot_path,
        "multimedia_demo": multimedia,
        "dask_demo": dask_result,
        "pyspark_notes": pyspark_note,
    }
    (reports / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    log.info("[done] pipeline complete: %s", json.dumps(summary["best_metrics"]))


if __name__ == "__main__":
    main()
