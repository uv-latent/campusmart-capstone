"""Filter, wrapper, embedded and dimensionality-reduction methods (Unit 4)."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def filter_selection(X: pd.DataFrame, variance_threshold: float = 0.01, corr_threshold: float = 0.95) -> Dict[str, Any]:
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).fillna(0)
    selector = VarianceThreshold(threshold=variance_threshold)
    kept_mask = selector.fit_transform(numeric)
    kept_variance = list(numeric.columns[selector.get_support()])

    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    redundant = [col for col in upper.columns if any(upper[col] > corr_threshold)]
    target_corr = {}
    if "is_high_value_next_30d" in numeric.columns:
        target_corr = (
            numeric.corr()["is_high_value_next_30d"].drop("is_high_value_next_30d").sort_values(ascending=False).round(3).to_dict()
        )
    return {
        "variance_kept": kept_variance,
        "variance_dropped": [c for c in numeric.columns if c not in kept_variance],
        "low_variance_shape": kept_mask.shape,
        "highly_correlated_pairs": redundant,
        "target_correlations": target_corr,
    }


def rfe_selection(X: pd.DataFrame, y: pd.Series, n_features: int) -> Dict[str, Any]:
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).fillna(0)
    rfe = RFE(
        LogisticRegression(solver="liblinear", max_iter=5000),
        n_features_to_select=min(n_features, numeric.shape[1]),
    )
    rfe.fit(numeric, y)
    return {
        "selected": list(numeric.columns[rfe.support_]),
        "ranking": dict(zip(numeric.columns, rfe.ranking_.tolist())),
    }


def embedded_selection(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).fillna(0)
    forest = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    forest.fit(numeric, y)
    importances = pd.Series(forest.feature_importances_, index=numeric.columns).sort_values(ascending=False)
    selector = SelectFromModel(forest, threshold="median", prefit=True)
    return {
        "importances": importances.round(4).to_dict(),
        "selected": list(numeric.columns[selector.get_support()]),
    }


def pca_projection(X: pd.DataFrame, n_components: int = 2) -> Tuple[np.ndarray, Dict[str, Any]]:
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).fillna(0)
    scaled = StandardScaler().fit_transform(numeric)
    pca = PCA(n_components=min(n_components, numeric.shape[1]), random_state=42)
    components = pca.fit_transform(scaled)
    return components, {
        "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 4).tolist(),
        "cumulative": round(float(np.cumsum(pca.explained_variance_ratio_)[-1]), 4),
        "n_components": components.shape[1],
    }


def tsne_projection(X: pd.DataFrame, perplexity: int = 25) -> Tuple[np.ndarray | None, Dict[str, Any]]:
    try:
        from sklearn.manifold import TSNE

        numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).fillna(0)
        scaled = StandardScaler().fit_transform(numeric)
        proj = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca").fit_transform(scaled)
        return proj, {"method": "tsne", "shape": list(proj.shape)}
    except Exception as exc:  # noqa: BLE001
        return None, {"method": "tsne", "error": str(exc)}
