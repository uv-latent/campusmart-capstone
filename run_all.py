"""One-command build: pipeline -> notebooks -> PDF report."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script: str) -> None:
    path = ROOT / "scripts" / script
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


def main() -> None:
    run("run_pipeline.py")
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    if len(notebooks) < 8:
        run("create_notebooks.py")
    run("build_report.py")
    print("\nBuild complete. Next: pytest -q, then python scripts/local_git_commit.py -m '...'")


if __name__ == "__main__":
    main()
