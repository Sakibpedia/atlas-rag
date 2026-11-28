"""The index: build, persist and search with all pipeline stages wired together."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .bm25 import BM25Index
from .data import Document
from .fusion import reciprocal_rank_fusion
from .lsa import LSAEmbedder
from .rerank import LogisticRanker, build_features
from .tokenizer import BPETokenizer, pre_tokenize, train_bpe
from .vector import top_k_indices

__all__ = ["Document", "RAGIndex", "ScoredDocument"]


@dataclass(frozen=True)
class ScoredDocument:
    document: Document
    score: float
    probability: float
    bm25: float
    dense: float


class RAGIndex:
    """A searchable corpus: lexical, dense, fused and reranked retrieval."""

    def __init__(
        self,
        documents: Sequence[Document],
        tokenizer: BPETokenizer,
        bm25: BM25Index,
        embedder: LSAEmbedder,
        ranker: LogisticRanker,
        cooccurrence: np.ndarray,
    ) -> None:
        self.documents = list(documents)
        self.tokenizer = tokenizer
        self.bm25 = bm25
        self.embedder = embedder
        self.ranker = ranker
        self.cooccurrence = cooccurrence
        self.doc_tokens = [tokenizer.encode(doc.title + " " + doc.text) for doc in documents]
        self.title_tokens = [tokenizer.encode(doc.title) for doc in documents]
        self._positions = {doc.id: position for position, doc in enumerate(self.documents)}
        self.words = [pre_tokenize(doc.title + " " + doc.text) for doc in documents]
        word_counts: Counter[str] = Counter()
        for words in self.words:
            word_counts.update(set(words))
        self.word_idf = {
            word: math.log(1.0 + (len(documents) - count + 0.5) / (count + 0.5))
            for word, count in word_counts.items()
        }
        self.inverse_vocab = {index: term for term, index in embedder.vocab.items()}

    @classmethod
    def build(
        cls,
        documents: Sequence[Document],
        n_components: int = 24,
        bpe_merges: int = 96,
        seed: int = 7,
    ) -> "RAGIndex":
        if not documents:
            raise ValueError("cannot build an index on no documents")
        tokenizer = train_bpe(
            [f"{doc.title} {doc.text}" for doc in documents],
            num_merges=bpe_merges,
        )
        doc_tokens = [tokenizer.encode(doc.title + " " + doc.text) for doc in documents]
        title_tokens = [tokenizer.encode(doc.title) for doc in documents]
        bm25 = BM25Index(doc_tokens)
        embedder = LSAEmbedder.fit(doc_tokens, n_components=n_components)

        counts = np.zeros((len(documents), len(embedder.vocab)), dtype=np.float64)
        for row, tokens in enumerate(doc_tokens):
            for token in tokens:
                index = embedder.vocab.get(token)
                if index is not None:
                    counts[row, index] += 1.0
        cooccurrence = counts.T @ counts
        norms = np.linalg.norm(cooccurrence, axis=1, keepdims=True)
        cooccurrence = cooccurrence / np.maximum(norms, 1e-12)

        index = cls(
            documents, tokenizer, bm25, embedder,
            LogisticRanker(), cooccurrence,
        )
        index.doc_tokens = doc_tokens
        index.title_tokens = title_tokens
        index._train_ranker(seed)
        return index

    def _train_ranker(self, seed: int) -> None:
        rng = random.Random(seed)
        matrices: list[np.ndarray] = []
        labels: list[float] = []
        total = len(self.documents)
        for positive, tokens in enumerate(self.doc_tokens):
            if len(tokens) < 8:
                continue
            start = rng.randrange(0, len(tokens) - 6)
            query = tokens[start : start + rng.randint(4, 7)]
            others = [index for index in range(total) if index != positive]
            negatives = rng.sample(others, min(3, len(others)))
            candidates = [positive] + negatives
            matrices.append(self.features_for(query, candidates))
            labels.extend([1.0] + [0.0] * len(negatives))
        if matrices:
            self.ranker.fit(np.vstack(matrices), np.asarray(labels))

    def features_for(
        self,
        query_terms: Sequence[str],
        candidate_indices: Sequence[int],
    ) -> np.ndarray:
        total = len(self.documents)
        bm25_scores = self.bm25.scores(query_terms)
        dense_scores = self.embedder.scores(query_terms)
        lexical_rank = top_k_indices(bm25_scores, total)
        dense_rank = top_k_indices(dense_scores, total)
        fused = reciprocal_rank_fusion([lexical_rank, dense_rank], total)
        return build_features(
            query_terms,
            candidate_indices,
            self.doc_tokens,
            self.title_tokens,
            bm25_scores,
            dense_scores,
            fused,
            self.bm25.idf,
            self.bm25.average_length,
        )

    def _raw_scores(self, terms: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = len(self.documents)
        bm25_scores = self.bm25.scores(terms)
        dense_scores = self.embedder.scores(terms)
        fused = reciprocal_rank_fusion(
            [
                top_k_indices(bm25_scores, total),
                top_k_indices(dense_scores, total),
            ],
            total,
        )
        return bm25_scores, dense_scores, fused

    def search(
        self,
        query: str,
        top_k: int = 10,
        strategy: str = "hybrid",
        terms: Sequence[str] | None = None,
    ) -> list[ScoredDocument]:
        """Search the index. Strategy: ``bm25``, ``dense``, ``hybrid`` or ``learned``."""
        if strategy not in {"bm25", "dense", "hybrid", "learned"}:
            raise ValueError(f"unknown strategy {strategy!r}")
        query_terms = list(terms) if terms is not None else self.tokenizer.encode(query)
        bm25_scores, dense_scores, fused = self._raw_scores(query_terms)

        if strategy == "bm25":
            primary = bm25_scores
        elif strategy == "dense":
            primary = dense_scores
        else:
            primary = fused

        total = len(self.documents)
        candidates = top_k_indices(primary, min(max(top_k * 3, 10), total))
        if not candidates:
            return []

        features = self.features_for(query_terms, candidates)
        probabilities = self.ranker.predict_proba(features)
        maximum = max(float(primary.max()), 1e-9)

        results: list[ScoredDocument] = []
        for position, document_index in enumerate(candidates):
            probability = float(probabilities[position])
            if strategy == "learned":
                score = probability
            else:
                score = 0.5 * float(primary[document_index]) / maximum + 0.5 * probability
            results.append(
                ScoredDocument(
                    document=self.documents[document_index],
                    score=score,
                    probability=probability,
                    bm25=float(bm25_scores[document_index]),
                    dense=float(dense_scores[document_index]),
                )
            )
        results.sort(key=lambda item: -item.score)
        return results[:top_k]

    def expand_query(self, terms: Iterable[str], limit: int = 2) -> list[str]:
        """Find corpus terms that co-occur with the query terms."""
        vector = np.zeros(len(self.embedder.vocab), dtype=np.float64)
        known: set[str] = set()
        for term in terms:
            known.add(term)
            index = self.embedder.vocab.get(term)
            if index is not None:
                vector += self.cooccurrence[index]
        for term in known:
            index = self.embedder.vocab.get(term)
            if index is not None:
                vector[index] = -np.inf
        return [
            self.inverse_vocab[index]
            for index in top_k_indices(vector, limit)
            if np.isfinite(vector[index])
        ]

    def coverage(self, words: Iterable[str], results: Sequence[ScoredDocument]) -> float:
        """IDF-weighted share of content words covered by the evidence.

        Unknown words get a floor weight of one so out-of-domain questions can
        score low instead of looking fully covered through common words.
        """
        unique = set(words)
        if not unique:
            return 0.0
        weights = {
            word: max(self.word_idf.get(word, 0.0), 1.0) for word in unique
        }
        evidence: set[str] = set()
        for result in results[:3]:
            position = self._positions.get(result.document.id)
            if position is not None:
                evidence.update(self.words[position])
        total_weight = sum(weights.values())
        if total_weight <= 0:
            return 0.0
        return sum(weights[word] for word in unique & evidence) / total_weight

    def save(self, path: str | Path) -> None:
        """Persist the index as a directory of JSON + .npz artifacts."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "arrays.npz",
            idf=self.embedder.idf,
            mean=self.embedder.mean,
            components=self.embedder.components,
            embeddings=self.embedder.document_embeddings,
            cooccurrence=self.cooccurrence,
        )
        metadata = {
            "version": 1,
            "documents": [
                {"id": doc.id, "title": doc.title, "source": doc.source, "text": doc.text}
                for doc in self.documents
            ],
            "tokenizer": self.tokenizer.to_dict(),
            "vocab": self.embedder.vocab,
            "bm25": {
                "k1": self.bm25.k1,
                "b": self.bm25.b,
                "df": dict(self.bm25.document_frequencies),
                "doc_count": self.bm25.doc_count,
                "average_length": self.bm25.average_length,
            },
            "ranker": self.ranker.to_dict(),
        }
        (directory / "meta.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "RAGIndex":
        directory = Path(path)
        metadata = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        arrays = np.load(directory / "arrays.npz")
        documents = [
            Document(**row) for row in metadata["documents"]
        ]
        tokenizer = BPETokenizer.from_dict(metadata["tokenizer"])
        vocab = {term: int(index) for term, index in metadata["vocab"].items()}
        embedder = LSAEmbedder(
            vocab,
            arrays["idf"],
            arrays["mean"],
            arrays["components"],
            arrays["embeddings"],
        )
        bm25 = BM25Index.__new__(BM25Index)
        bm25.k1 = metadata["bm25"]["k1"]
        bm25.b = metadata["bm25"]["b"]
        bm25.document_frequencies = Counter(metadata["bm25"]["df"])
        bm25.doc_count = metadata["bm25"]["doc_count"]
        bm25.average_length = metadata["bm25"]["average_length"]
        bm25.term_frequencies = [
            Counter(tokenizer.encode(doc.title + " " + doc.text))
            for doc in documents
        ]
        bm25.doc_lengths = np.asarray(
            [len(tokens) for tokens in bm25.term_frequencies], dtype=np.float64
        )
        return cls(
            documents,
            tokenizer,
            bm25,
            embedder,
            LogisticRanker.from_dict(metadata["ranker"]),
            arrays["cooccurrence"],
        )
