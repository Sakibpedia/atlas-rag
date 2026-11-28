import pytest

from atlas_rag.agent import QueryAgent
from atlas_rag.data import load_corpus
from atlas_rag.evaluate import OOD_QUESTIONS
from atlas_rag.index import RAGIndex


@pytest.fixture(scope="module")
def agent():
    index = RAGIndex.build(load_corpus(), n_components=16, bpe_merges=64)
    return QueryAgent(index)


def test_plan_returns_a_known_strategy(agent):
    plan = agent.plan("How does BM25 rank documents?")
    assert plan.strategy in {"bm25", "dense", "hybrid"}
    assert plan.top_k >= 3
    assert plan.subqueries == ("How does BM25 rank documents?",)


def test_grounded_answer_has_citations(agent):
    answer = agent.run("How does reciprocal rank fusion combine ranked lists?")
    assert not answer.abstained
    assert answer.citations
    assert "doc-022" in answer.citations
    assert f"[{answer.citations[0]}]" in answer.text


def test_answer_trace_records_decisions(agent):
    answer = agent.run("What does the learning rate do in gradient descent?")
    kinds = [step.kind for step in answer.trace]
    assert "plan" in kinds and "retrieve" in kinds and "answer" in kinds
    assert 1 <= answer.hops <= agent.max_hops


def test_out_of_domain_question_abstains(agent):
    for question in OOD_QUESTIONS:
        answer = agent.run(question.query)
        assert answer.abstained
        assert answer.citations == ()
        assert "enough evidence" in answer.text


def test_strict_thresholds_force_abstention(agent):
    strict = QueryAgent(agent.index, min_confidence=1.0, min_coverage=1.0)
    answer = strict.run("How does self-attention compute weights?")
    assert answer.abstained


def test_merge_keeps_best_score_per_document(agent):
    results = agent.index.search("attention", top_k=3)
    merged = QueryAgent._merge(results, results)
    ids = [item.document.id for item in merged]
    assert len(ids) == len(set(ids))
    assert [item.score for item in merged] == sorted(
        [item.score for item in merged], reverse=True
    )


def test_max_hops_validation():
    with pytest.raises(ValueError):
        QueryAgent(RAGIndex.build(load_corpus()), max_hops=0)
