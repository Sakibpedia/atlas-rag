"""Reproducible retrieval and grounded-answer evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .agent import QueryAgent
from .data import Question
from .index import RAGIndex

OOD_QUESTIONS = (
    Question("ood-001", "Who won the 1999 cricket world cup?", (), ()),
    Question("ood-002", "What is the capital of Australia?", (), ()),
    Question("ood-003", "How do you bake a chocolate cake?", (), ()),
)


@dataclass(frozen=True)
class StrategyReport:
    strategy: str
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    grounded: float
    answer_accuracy: float
    abstention_precision: float
    abstention_recall: float


def recall_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    wanted = set(gold)
    if not wanted:
        return 0.0
    return len(wanted & set(retrieved[:k])) / len(wanted)


def reciprocal_rank(retrieved: Sequence[str], gold: Iterable[str]) -> float:
    wanted = set(gold)
    for position, document_id in enumerate(retrieved, start=1):
        if document_id in wanted:
            return 1.0 / position
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    wanted = set(gold)
    if not wanted:
        return 0.0
    dcg = 0.0
    for position, document_id in enumerate(retrieved[:k], start=1):
        if document_id in wanted:
            dcg += 1.0 / math.log2(position + 1.0)
    ideal = sum(1.0 / math.log2(position + 1.0) for position in range(1, min(len(wanted), k) + 1))
    return dcg / ideal if ideal else 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(
    index: RAGIndex,
    questions: Sequence[Question],
    strategies: Sequence[str] = ("bm25", "dense", "hybrid", "agent"),
    k: int = 5,
) -> dict[str, StrategyReport]:
    """Run every strategy over the benchmark and return aggregate metrics."""
    agent: QueryAgent | None = None
    if "agent" in strategies:
        agent = QueryAgent(index)

    reports: dict[str, StrategyReport] = {}
    for strategy in strategies:
        recalls3: list[float] = []
        recalls5: list[float] = []
        ranks: list[float] = []
        ndcgs: list[float] = []
        grounded: list[float] = []
        accuracy: list[float] = []

        for question in questions:
            if strategy == "agent" and agent is not None:
                answer = agent.run(question.query)
                retrieved = [item.document.id for item in answer.evidence]
                correct = bool(set(answer.citations) & set(question.gold))
                has_terms = all(
                    term.lower() in answer.text.lower() for term in question.answer_terms
                )
                grounded.append(float(correct))
                accuracy.append(float(correct and has_terms))
            else:
                retrieved = [
                    item.document.id
                    for item in index.search(question.query, top_k=k, strategy=strategy)
                ]
            recalls3.append(recall_at_k(retrieved, question.gold, 3))
            recalls5.append(recall_at_k(retrieved, question.gold, 5))
            ranks.append(reciprocal_rank(retrieved, question.gold))
            ndcgs.append(ndcg_at_k(retrieved, question.gold, 5))

        precision = recall = 0.0
        if strategy == "agent" and agent is not None:
            abstained_correct = 0
            abstained_total = 0
            answerable_abstained = 0
            for question in OOD_QUESTIONS:
                answer = agent.run(question.query)
                abstained_total += 1
                abstained_correct += int(answer.abstained)
            for question in questions:
                answer = agent.run(question.query)
                answerable_abstained += int(answer.abstained)
            precision = (
                abstained_correct / abstained_total if abstained_total else 0.0
            )
            recall = (
                (len(questions) - answerable_abstained) / len(questions)
                if questions
                else 0.0
            )

        reports[strategy] = StrategyReport(
            strategy=strategy,
            recall_at_3=_mean(recalls3),
            recall_at_5=_mean(recalls5),
            mrr=_mean(ranks),
            ndcg_at_5=_mean(ndcgs),
            grounded=_mean(grounded),
            answer_accuracy=_mean(accuracy),
            abstention_precision=precision,
            abstention_recall=recall,
        )
    return reports


def comparison_table(reports: Mapping[str, StrategyReport]) -> str:
    """Render a Markdown comparison table."""
    header = (
        "| Strategy | R@3 | R@5 | MRR | nDCG@5 | Grounded | Accurate | Abstain P | Abstain R |"
    )
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, separator]
    for strategy, report in reports.items():
        rows.append(
            f"| {strategy} | {report.recall_at_3:.3f} | {report.recall_at_5:.3f} | "
            f"{report.mrr:.3f} | {report.ndcg_at_5:.3f} | {report.grounded:.3f} | "
            f"{report.answer_accuracy:.3f} | {report.abstention_precision:.3f} | "
            f"{report.abstention_recall:.3f} |"
        )
    return "\n".join(rows)
