import pytest

from atlas_rag.data import load_corpus, load_questions
from atlas_rag.evaluate import (
    comparison_table,
    evaluate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from atlas_rag.index import RAGIndex


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["b"], 3) == 1.0
    assert recall_at_k(["a", "b", "c"], ["b"], 1) == 0.0
    assert recall_at_k(["a"], ["a", "b"], 5) == 0.5
    assert recall_at_k(["a"], [], 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["b", "a"], ["b"]) == 1.0
    assert reciprocal_rank(["a"], ["b"]) == 0.0


def test_ndcg_at_k():
    assert ndcg_at_k(["a", "b"], ["a"], 2) == 1.0
    assert ndcg_at_k(["b", "a"], ["a"], 2) < 1.0
    assert ndcg_at_k(["a"], [], 2) == 0.0


@pytest.fixture(scope="module")
def reports():
    index = RAGIndex.build(load_corpus(), n_components=16, bpe_merges=64)
    return evaluate(index, load_questions())


def test_evaluate_covers_all_strategies(reports):
    assert set(reports) == {"bm25", "dense", "hybrid", "agent"}
    for report in reports.values():
        for value in vars(report).values():
            if isinstance(value, float):
                assert 0.0 <= value <= 1.0


def test_agent_is_grounded_and_abstains(reports):
    agent = reports["agent"]
    assert agent.grounded >= 0.8
    assert agent.answer_accuracy >= 0.7
    assert agent.abstention_precision == 1.0
    assert agent.abstention_recall >= 0.8


def test_dense_retrieval_beats_bm25_on_recall(reports):
    assert reports["dense"].recall_at_5 > reports["bm25"].recall_at_5


def test_comparison_table(reports):
    table = comparison_table(reports)
    assert "| Strategy |" in table
    for strategy in reports:
        assert strategy in table
