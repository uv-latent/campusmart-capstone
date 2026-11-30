"""Create the capstone's meaningful, staged local Git history.

Uses scripts/local_git_commit.py (pure-Python dulwich) so the Git CLI is not
required. Each call stages a disjoint set of files, creating real commits.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMMITS = [
    (
        "chore: scaffold capstone repository",
        [
            "README.md", "requirements.txt", ".gitignore", "run_all.py",
            "config/*", "src/__init__.py", "scripts/__init__.py",
            "docs/architecture.md", "docs/data_dictionary.md", "data/README.md",
        ],
    ),
    (
        "feat(data): add deterministic synthetic CampusMart generator",
        ["src/data/__init__.py", "src/data/generate_synthetic.py"],
    ),
    (
        "feat(data): add loaders, cleaning, validation, outliers and versioning",
        [
            "src/data/loaders.py", "src/data/cleaning.py", "src/data/validation.py",
            "src/data/outliers.py", "src/data/versioning.py",
        ],
    ),
    (
        "feat(api): add local mock REST server for nested JSON acquisition",
        ["src/api/__init__.py", "src/api/mock_api.py", "scripts/start_mock_api.py"],
    ),
    (
        "feat(eda): add profiling, analysis, static charts and dashboard",
        ["src/eda/*", "src/viz/*"],
    ),
    (
        "feat(features): add encoding, dates, text, imbalance and multimedia demo",
        ["src/features/*"],
    ),
    (
        "feat(models): add pipelines, feature selection, training and tracking",
        ["src/models/*", "src/tracking/*"],
    ),
    (
        "feat(scale): add Dask, PySpark notes and production runner",
        [
            "src/scale/*", "scripts/run_pipeline.py", "scripts/create_notebooks.py",
            "scripts/build_report.py", "scripts/create_screenshots.py",
            "scripts/local_git_commit.py", "scripts/make_commits.py",
        ],
    ),
    (
        "test: add pytest suite for reproducibility, schema and pipeline",
        ["tests/*"],
    ),
    (
        "docs: add notebooks, generated data, dashboards, model and PDF report",
        [
            "notebooks/*", "data/raw/*", "data/processed/*", "data/interim/*",
            "dashboards/*", "reports/*", "models/*",
            "docs/CAPSTONE_REPORT.md", "docs/CAPSTONE_REPORT.pdf",
            "docs/session_mapping.md",
        ],
    ),
]


def main() -> None:
    helper = ROOT / "scripts" / "local_git_commit.py"
    for message, patterns in COMMITS:
        cmd = [sys.executable, str(helper), "-m", message, "--include", *patterns]
        print(f"\n>>> {message}")
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
