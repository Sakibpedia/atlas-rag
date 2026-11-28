"""Small NumPy linear-algebra helpers shared by the retrievers."""

from __future__ import annotations

import numpy as np


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize each row of a 2-D array to unit length."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def cosine_scores(query_vector: np.ndarray, document_matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query and every row of a matrix."""
    query = l2_normalize(query_vector)[0]
    documents = l2_normalize(document_matrix)
    return documents @ query


def top_k_indices(scores: np.ndarray, k: int) -> list[int]:
    """Indices of the k largest scores, highest first."""
    if scores.size == 0 or k <= 0:
        return []
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [int(index) for index in order[: min(k, scores.size)]]


def standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score columns; zero-variance columns stay zero."""
    matrix = np.asarray(matrix, dtype=np.float64)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    safe = np.where(std < 1e-12, 1.0, std)
    return (matrix - mean) / safe, mean, safe
