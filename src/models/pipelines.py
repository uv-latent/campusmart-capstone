"""Reusable preprocessing + model pipelines (Sessions 33, 42-43)."""
from __future__ import annotations

from typing import Sequence

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(numeric_cols: Sequence[str], categorical_cols: Sequence[str]) -> ColumnTransformer:
    numeric = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, list(numeric_cols)),
            ("cat", categorical, list(categorical_cols)),
        ],
        remainder="drop",
    )


def make_pipeline(preprocessor: ColumnTransformer, estimator, smote_k: int | None = None) -> Pipeline:
    """Build a leak-proof pipeline; SMOTE is applied only during fit on training folds."""
    steps = [("prep", preprocessor)]
    if smote_k:
        steps.append(("smote", SMOTE(k_neighbors=smote_k, random_state=42)))
    steps.append(("model", estimator))
    return Pipeline(steps)
