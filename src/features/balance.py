"""Imbalance handling from Session 32."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def class_counts(y: pd.Series | np.ndarray) -> Dict[str, int]:
    values = pd.Series(y).value_counts().sort_index()
    return {str(k): int(v) for k, v in values.items()}


def balance_classes(
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "smote",
    k_neighbors: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Apply ROS, RUS or SMOTE and report before/after class counts."""
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    before = class_counts(y)
    if method == "oversample":
        sampler: Any = RandomOverSampler(random_state=random_state)
    elif method == "undersample":
        sampler = RandomUnderSampler(random_state=random_state)
    elif method == "smote":
        smallest = min(before.values())
        k = min(k_neighbors, max(1, smallest - 1))
        sampler = SMOTE(k_neighbors=k, random_state=random_state)
    else:
        raise ValueError("method must be one of: smote, oversample, undersample")

    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res, {"method": method, "before": before, "after": class_counts(y_res)}
