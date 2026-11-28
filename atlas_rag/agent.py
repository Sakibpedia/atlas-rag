"""The agent: learned query routing, retrieval, reflection and grounded answers."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import numpy as np

from .index import RAGIndex, ScoredDocument
from .tokenizer import content_words

STRATEGIES = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Plan:
    strategy: str
    top_k: int
    subqueries: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Step:
    kind: str
    detail: str


@dataclass(frozen=True)
class Answer:
    query: str
    text: str
    evidence: tuple[ScoredDocument, ...]
    citations: tuple[str, ...]
    confidence: float
    coverage: float
    abstained: bool
    hops: int
    trace: tuple[Step, ...] = field(default_factory=tuple)


class QueryAgent:
    """A small retrieval agent with a learned router and a reflection loop."""

    def __init__(
        self,
        index: RAGIndex,
        max_hops: int = 2,
        min_confidence: float = 0.25,
        min_coverage: float = 0.50,
    ) -> None:
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        self.index = index
        self.max_hops = max_hops
        self.min_confidence = min_confidence
        self.min_coverage = min_coverage
        self._title_terms = {
            token for title in index.title_tokens for token in title
        }
        self._router_weights, self._router_bias = self._train_router()

    def _router_features(self, terms: list[str]) -> np.ndarray:
        count = max(len(terms), 1)
        idf = self.index.bm25.idf
        vocab = self.index.embedder.vocab
        weights = [idf(term) for term in terms]
        return np.asarray(
            [
                min(len(terms) / 12.0, 1.0),
                sum(term in vocab for term in terms) / count,
                sum(weights) / count,
                max(weights, default=0.0),
                len(set(terms)) / count,
                sum(term.endswith("</w>") for term in terms) / count,
                sum(term in self._title_terms for term in terms) / count,
            ],
            dtype=np.float64,
        )

    def _train_router(self) -> tuple[np.ndarray, np.ndarray]:
        """Train a 3-class softmax router on synthetic corpus-derived queries."""
        rng = random.Random(11)
        examples: list[list[str]] = []
        labels: list[int] = []
        for tokens in self.index.doc_tokens:
            if len(tokens) < 8:
                continue
            start = rng.randrange(0, len(tokens) - 6)
            span = tokens[start : start + rng.randint(4, 7)]
            related = self.index.expand_query(span, 2)
            examples.append(span)
            labels.append(0)  # exact span -> lexical route
            examples.append(span + related[:1])
            labels.append(2)  # expanded -> hybrid route
            if related:
                examples.append([related[0]] + span[1:-1])
                labels.append(1)  # paraphrase-like -> dense route

        matrix = np.vstack([self._router_features(item) for item in examples])
        targets = np.asarray(labels, dtype=np.int64)
        weights = np.zeros((matrix.shape[1], len(STRATEGIES)), dtype=np.float64)
        bias = np.zeros(len(STRATEGIES), dtype=np.float64)
        for _ in range(250):
            logits = matrix @ weights + bias
            logits -= logits.max(axis=1, keepdims=True)
            exponentials = np.exp(logits)
            probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
            probabilities[np.arange(len(targets)), targets] -= 1.0
            weights -= 0.1 * matrix.T @ probabilities / len(targets)
            bias -= 0.1 * probabilities.mean(axis=0)
        return weights, bias

    def plan(self, query: str) -> Plan:
        terms = self.index.tokenizer.encode(query)
        logits = self._router_features(terms) @ self._router_weights + self._router_bias
        logits -= logits.max()
        exponentials = np.exp(logits)
        probabilities = exponentials / exponentials.sum()
        choice = int(np.argmax(probabilities))
        return Plan(
            strategy=STRATEGIES[choice],
            top_k=3 + min(4, len(terms) // 3),
            subqueries=(query,),
            reason=f"learned router chose {STRATEGIES[choice]} (p={probabilities[choice]:.2f})",
        )

    @staticmethod
    def _merge(
        first: list[ScoredDocument], second: list[ScoredDocument]
    ) -> list[ScoredDocument]:
        Best: dict[str, ScoredDocument] = {}
        for item in first + second:
            key = item.document.id
            if key not in Best or item.score > Best[key].score:
                Best[key] = item
        return sorted(Best.values(), key=lambda item: -item.score)

    def _sentences(
        self,
        query_words: list[str],
        results: list[ScoredDocument],
        limit: int = 4,
    ) -> list[tuple[str, str]]:
        candidates: list[tuple[float, str, str]] = []
        wanted = set(query_words)
        for result in results[:2]:
            for sentence in re.split(r"(?<=[.!?])\s+", result.document.text):
                cleaned = sentence.strip()
                if not cleaned:
                    continue
                matched = wanted & set(content_words(cleaned))
                overlap = sum(self.index.word_idf.get(word, 0.0) for word in matched)
                score = overlap + 0.05 * len(matched) + 0.4 * result.probability
                candidates.append((score, result.document.id, cleaned))
        candidates.sort(key=lambda item: -item[0])
        seen: set[str] = set()
        chosen: list[tuple[str, str]] = []
        for _, document_id, sentence in candidates:
            if sentence in seen:
                continue
            seen.add(sentence)
            chosen.append((sentence, document_id))
            if len(chosen) == limit:
                break
        return chosen

    def run(self, query: str) -> Answer:
        terms = self.index.tokenizer.encode(query)
        query_words = content_words(query)
        plan = self.plan(query)
        trace = [Step("plan", plan.reason)]

        results = self.index.search(
            query, top_k=plan.top_k, strategy=plan.strategy, terms=terms
        )
        trace.append(Step("retrieve", f"{plan.strategy}: {len(results)} candidates"))
        coverage = self.index.coverage(query_words, results)
        hops = 1

        if coverage < self.min_coverage and hops < self.max_hops:
            related = self.index.expand_query(terms, limit=2)
            if related:
                expanded = list(terms) + related
                refined = self.index.search(
                    query, top_k=plan.top_k, strategy="hybrid", terms=expanded
                )
                merged = self._merge(results, refined)
                new_coverage = self.index.coverage(query_words, merged)
                if new_coverage > coverage:
                    results = merged
                    coverage = new_coverage
                    trace.append(
                        Step("refine", f"added {related}; coverage {coverage:.2f}")
                    )
                else:
                    trace.append(Step("reflect", "expansion did not improve coverage"))
            else:
                trace.append(Step("reflect", "no expansion terms available"))
            hops += 1

        top = results[:3]
        probability = top[0].probability if top else 0.0
        confidence = 0.6 * probability + 0.4 * coverage
        abstained = confidence < self.min_confidence or not top

        if abstained:
            text = (
                "I don't have enough evidence to answer that confidently "
                f"(confidence {confidence:.2f}, coverage {coverage:.2f})."
            )
            citations: tuple[str, ...] = ()
        else:
            lines = [
                f"Grounded answer (confidence {confidence:.2f}, coverage {coverage:.2f}):",
            ]
            citations_list: list[str] = []
            for sentence, document_id in self._sentences(query_words, top):
                citations_list.append(document_id)
                lines.append(f"- {sentence} [{document_id}]")
            citations = tuple(citations_list)
            text = "\n".join(lines)

        trace.append(
            Step("answer", f"{'abstained' if abstained else 'grounded'} in {hops} hop(s)")
        )
        return Answer(
            query=query,
            text=text,
            evidence=tuple(top),
            citations=citations,
            confidence=confidence,
            coverage=coverage,
            abstained=abstained,
            hops=hops,
            trace=tuple(trace),
        )
