"""Okapi BM25 lexical retriever, implemented with NumPy."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

import numpy as np


class BM25Index:
    """Classic BM25 scoring over a fixed set of tokenized documents."""

    def __init__(
        self,
        documents: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0 or not 0.0 <= b <= 1.0:
            raise ValueError("k1 must be positive and b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.doc_lengths = np.asarray([len(doc) for doc in documents], dtype=np.float64)
        self.average_length = float(self.doc_lengths.mean()) if documents else 1.0
        self.average_length = max(self.average_length, 1.0)
        self.term_frequencies: list[Counter[str]] = [Counter(doc) for doc in documents]
        self.document_frequencies: Counter[str] = Counter()
        for document in documents:
            self.document_frequencies.update(set(document))

    def idf(self, term: str) -> float:
        frequency = self.document_frequencies.get(term, 0)
        if frequency == 0:
            return 0.0
        return math.log(
            1.0 + (self.doc_count - frequency + 0.5) / (frequency + 0.5)
        )

    def scores(self, query_terms: Iterable[str]) -> np.ndarray:
        result = np.zeros(self.doc_count, dtype=np.float64)
        if self.doc_count == 0:
            return result
        for term in query_terms:
            inverse = self.idf(term)
            if inverse == 0.0:
                continue
            frequencies = np.asarray(
                [document.get(term, 0) for document in self.term_frequencies],
                dtype=np.float64,
            )
            denominator = frequencies + self.k1 * (
                1.0 - self.b + self.b * self.doc_lengths / self.average_length
            )
            result += inverse * frequencies * (self.k1 + 1.0) / denominator
        return result
