"""TF-IDF + truncated SVD dense embeddings, learned from the corpus."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

from .vector import l2_normalize


class LSAEmbedder:
    """Maps token sequences into a dense latent space via SVD."""

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        mean: np.ndarray,
        components: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> None:
        self.vocab = vocab
        self.idf = idf
        self.mean = mean
        self.components = components
        self.document_embeddings = document_embeddings

    @classmethod
    def fit(
        cls,
        documents: Sequence[Sequence[str]],
        n_components: int = 24,
    ) -> "LSAEmbedder":
        if not documents:
            raise ValueError("cannot fit an embedder on no documents")
        document_frequencies: Counter[str] = Counter()
        for document in documents:
            document_frequencies.update(set(document))
        vocab = {term: index for index, term in enumerate(sorted(document_frequencies))}
        total = len(documents)
        idf = np.asarray(
            [
                math.log((1.0 + total) / (1.0 + document_frequencies[term])) + 1.0
                for term in vocab
            ],
            dtype=np.float64,
        )

        term_matrix = np.zeros((total, len(vocab)), dtype=np.float64)
        for row, document in enumerate(documents):
            for term in document:
                index = vocab.get(term)
                if index is not None:
                    term_matrix[row, index] += 1.0
        weighted = l2_normalize(term_matrix * idf)
        mean = weighted.mean(axis=0)
        centered = weighted - mean

        _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
        dimension = min(n_components, right_vectors.shape[0])
        components = right_vectors[:dimension].T
        embeddings = l2_normalize(centered @ components)
        return cls(vocab, idf, mean, components, embeddings)

    @property
    def dimensions(self) -> int:
        return int(self.components.shape[1])

    def embed(self, terms: Iterable[str]) -> np.ndarray:
        vector = np.zeros(len(self.vocab), dtype=np.float64)
        for term in terms:
            index = self.vocab.get(term)
            if index is not None:
                vector[index] += 1.0
        vector = (vector * self.idf) - self.mean
        return l2_normalize(vector @ self.components)[0]

    def scores(self, terms: Iterable[str]) -> np.ndarray:
        query = self.embed(terms)
        return self.document_embeddings @ query
