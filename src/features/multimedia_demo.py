"""Tiny synthetic image-feature demonstration for Session 34."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def run_multimedia_demo(reports_dir: str | Path, seed: int = 42) -> Dict[str, Any]:
    """Create a small synthetic thumbnail and extract simple pixel features."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # A synthetic 8x8 'product thumbnail': bright rectangle on a darker background.
    image = np.full((8, 8), 0.25)
    image[2:6, 2:6] = 0.85
    image = np.clip(image + rng.normal(0, 0.05, size=image.shape), 0, 1)

    features = {
        "shape": list(image.shape),
        "mean_intensity": round(float(image.mean()), 4),
        "std_intensity": round(float(image.std()), 4),
        "dark_pixel_ratio": round(float((image < 0.45).mean()), 4),
        "horizontal_edge_strength": round(float(np.abs(np.diff(image, axis=1)).mean()), 4),
        "note": "Pixels are features here; CNNs would learn them automatically.",
    }
    (reports_dir / "multimedia_features.json").write_text(
        json.dumps(features, indent=2), encoding="utf-8"
    )
    image_path = reports_dir / "synthetic_thumbnail.png"
    plt.imsave(image_path, image, cmap="gray", vmin=0, vmax=1)
    features["image_path"] = str(image_path)
    return features
