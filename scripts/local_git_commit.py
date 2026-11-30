"""
Create real Git commits without the Git CLI, using pure-Python dulwich.

Examples:
  python scripts/local_git_commit.py -m "chore: initial scaffold"
  python scripts/local_git_commit.py -m "feat(data): generated artifacts" --include "data/*" "config/*"
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDES = [
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", "mlruns", "mlflow.db",
    "*.pyc", "*.pyo", "*.db-journal", "*.tmp",
]


def excluded(rel: str) -> bool:
    parts = Path(rel).parts
    if any(p in EXCLUDES for p in parts):
        return True
    return any(fnmatch.fnmatch(rel, pattern) for pattern in EXCLUDES)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--message", required=True)
    parser.add_argument("--include", nargs="*", default=None,
                        help="fnmatch patterns relative to repo root; default = all tracked files")
    args = parser.parse_args()

    try:
        from dulwich import porcelain
    except ImportError as exc:
        raise SystemExit("Install dulwich first: python -m pip install dulwich") from exc

    repo = ROOT / ".git"
    if not repo.exists():
        porcelain.init(str(ROOT))
        print("Initialized local Git repository.")

    paths = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if excluded(rel):
            continue
        if args.include and not any(fnmatch.fnmatch(rel, pat) for pat in args.include):
            continue
        paths.append(rel)

    if not paths:
        raise SystemExit("No files matched; nothing to commit.")

    porcelain.add(str(ROOT), paths)
    identity = "Utkarsh Verma <2601060046+uv-latent@users.noreply.github.com>"
    commit_id = porcelain.commit(
        str(ROOT), args.message, author=identity, committer=identity
    )
    print(f"Committed {len(paths)} files: {commit_id.decode()[:12]} — {args.message}")


if __name__ == "__main__":
    main()
