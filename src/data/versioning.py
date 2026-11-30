"""Reproducibility helpers: versioned filenames, manifest and metadata (Session 11)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import pandas as pd


def save_versioned(
    df: pd.DataFrame,
    name: str,
    folder: str | Path,
    seed: int,
    version: str = "v1",
) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{version}_seed{seed}.csv"
    df.to_csv(path, index=False)
    return path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_manifest(paths: Iterable[str | Path], seed: int, version: str) -> Dict[str, Any]:
    items = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            continue
        item: Dict[str, Any] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path, nrows=5)
                item["columns"] = list(df.columns)
            except Exception:  # noqa: BLE001
                pass
        items.append(item)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "version": version,
        "files": items,
    }


def write_metadata(path: str | Path, payload: Dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
