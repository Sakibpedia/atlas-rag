"""Rank aggregation via reciprocal rank fusion."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    size: int,
    constant: int = 60,
) -> np.ndarray:
    """Fuse ranked lists of document indices into one score vector."""
    if constant <= 0:
        raise ValueError("constant must be positive")
    scores = np.zeros(max(size, 0), dtype=np.float64)
    for ranking in rankings:
        for rank, document_index in enumerate(ranking, start=1):
            if 0 <= document_index < scores.size:
                scores[document_index] += 1.0 / (constant + rank)
    return scores
