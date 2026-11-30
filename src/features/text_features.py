"""Bag-of-Words and TF-IDF text features (Session 31)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

POSITIVE = {"great", "fast", "lovely", "useful", "good", "happy", "perfect"}
NEGATIVE = {"late", "broken", "slow", "poor", "bad", "missing", "disappointed"}


def lexical_features(reviews: pd.Series) -> pd.DataFrame:
    """Simple interpretable text-derived numeric features."""
    text = reviews.fillna("").astype(str).str.lower()
    tokens = text.str.findall(r"[a-z]+")
    return pd.DataFrame(
        {
            "review_length": text.str.len(),
            "review_word_count": tokens.apply(len),
            "positive_word_count": tokens.apply(lambda ws: sum(w in POSITIVE for w in ws)),
            "negative_word_count": tokens.apply(lambda ws: sum(w in NEGATIVE for w in ws)),
        },
        index=reviews.index,
    )


def bag_of_words(reviews: pd.Series, max_features: int = 40):
    cv = CountVectorizer(max_features=max_features, stop_words="english")
    matrix = cv.fit_transform(reviews.fillna("").astype(str))
    return matrix, cv.get_feature_names_out().tolist()


def tfidf_features(reviews: pd.Series, max_features: int = 40, vocabulary_path: str | None = None):
    tfidf = TfidfVectorizer(max_features=max_features, stop_words="english", ngram_range=(1, 2))
    matrix = tfidf.fit_transform(reviews.fillna("").astype(str))
    if vocabulary_path:
        Path(vocabulary_path).write_text(
            json.dumps(
                {"features": tfidf.get_feature_names_out().tolist(), "shape": list(matrix.shape)},
                indent=2,
            ),
            encoding="utf-8",
        )
    return matrix, tfidf
