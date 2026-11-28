"""A learned logistic reranker trained from corpus-generated pairs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .vector import standardize

FEATURE_NAMES = (
    "bm25",
    "dense",
    "fusion",
    "coverage",
    "weighted_coverage",
    "title_overlap",
    "phrase_match",
    "length_fit",
)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def build_features(
    query_terms: Sequence[str],
    candidate_indices: Sequence[int],
    document_tokens: Sequence[Sequence[str]],
    title_tokens: Sequence[Sequence[str]],
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    fusion_scores: np.ndarray,
    idf: Callable[[str], float],
    average_length: float,
) -> np.ndarray:
    """Build the eight reranking features for each candidate document."""
    query_set = set(query_terms)
    denominators = [max(idf(term), 1e-6) for term in query_set]
    query_weight = sum(denominators) or 1.0
    phrase = " ".join(query_terms).lower()
    maximum_bm25 = max(float(bm25_scores.max()), 1e-9)
    maximum_fusion = max(float(fusion_scores.max()), 1e-9)

    rows: list[list[float]] = []
    for index in candidate_indices:
        tokens = set(document_tokens[index])
        titles = set(title_tokens[index])
        matched = query_set & tokens
        weighted = sum(idf(term) for term in matched)
        length_ratio = len(document_tokens[index]) / max(average_length, 1.0)
        length_fit = 1.0 / (1.0 + abs(math.log(max(length_ratio, 1e-6))))
        rows.append(
            [
                float(bm25_scores[index]) / maximum_bm25,
                float(dense_scores[index]),
                float(fusion_scores[index]) / maximum_fusion,
                len(matched) / max(len(query_set), 1),
                weighted / query_weight,
                len(query_set & titles) / max(len(query_set), 1),
                float(phrase in " ".join(document_tokens[index]).lower()),
                length_fit,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class LogisticRanker:
    """Binary logistic regression with L2 regularization."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        self.weights = weights
        self.bias = bias
        self.mean = mean
        self.std = std

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        learning_rate: float = 0.08,
        epochs: int = 400,
        l2: float = 1e-4,
    ) -> "LogisticRanker":
        matrix = np.asarray(features, dtype=np.float64)
        targets = np.asarray(labels, dtype=np.float64)
        if matrix.size == 0:
            raise ValueError("cannot train a ranker on no examples")
        if len(np.unique(targets)) < 2:
            raise ValueError("training labels must contain both classes")
        normalized, mean, std = standardize(matrix)

        weights = np.zeros(normalized.shape[1], dtype=np.float64)
        bias = 0.0
        count = len(targets)
        for _ in range(epochs):
            probabilities = sigmoid(normalized @ weights + bias)
            error = probabilities - targets
            gradient = normalized.T @ error / count + l2 * weights
            weights -= learning_rate * gradient
            bias -= learning_rate * float(error.mean())
        self.weights = weights
        self.bias = bias
        self.mean = mean
        self.std = std
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.weights is None or self.mean is None or self.std is None:
            raise RuntimeError("ranker has not been fitted")
        normalized = (np.asarray(features, dtype=np.float64) - self.mean) / self.std
        return sigmoid(normalized @ self.weights + self.bias)

    def to_dict(self) -> dict[str, object]:
        if self.weights is None:
            raise RuntimeError("ranker has not been fitted")
        return {
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "features": list(FEATURE_NAMES),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "LogisticRanker":
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRanker":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def top_features(self) -> list[tuple[str, float]]:
        """Signed weights, largest magnitude first — useful in the README."""
        if self.weights is None:
            return []
        pairs = list(zip(FEATURE_NAMES, [float(value) for value in self.weights]))
        return sorted(pairs, key=lambda pair: -abs(pair[1]))
