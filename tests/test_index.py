import pytest

from atlas_rag.data import load_corpus
from atlas_rag.index import RAGIndex


@pytest.fixture(scope="module")
def index():
    return RAGIndex.build(load_corpus(), n_components=16, bpe_merges=64)


def test_build_populates_all_stages(index):
    assert len(index.documents) == 26
    assert index.embedder.dimensions <= 16
    assert index.tokenizer.vocab_size > 0
    assert index.ranker.weights is not None


def test_search_strategies_return_ranked_results(index):
    for strategy in ("bm25", "dense", "hybrid", "learned"):
        results = index.search("How does BM25 rank documents?", top_k=3, strategy=strategy)
        assert len(results) == 3
        assert results[0].score >= results[1].score >= results[2].score


def test_top_k_is_respected(index):
    assert len(index.search("attention", top_k=2)) == 2
    assert index.search("attention", top_k=0) == []


def test_unknown_strategy_rejected(index):
    with pytest.raises(ValueError):
        index.search("attention", strategy="magic")


def test_relevant_document_is_retrieved(index):
    results = index.search("What does the k1 parameter control in BM25?", top_k=5)
    assert "doc-002" in [item.document.id for item in results]


def test_query_expansion_uses_corpus_terms(index):
    related = index.expand_query(["retrieval"], limit=2)
    assert len(related) <= 2
    assert all(isinstance(term, str) for term in related)


def test_coverage_distinguishes_in_and_out_of_domain(index):
    results = index.search("How does reciprocal rank fusion work?", top_k=5)
    high = index.coverage(["reciprocal", "rank", "fusion"], results)
    low = index.coverage(["cricket", "australia", "cake"], results)
    assert high > low


def test_save_and_load_preserve_search(index, tmp_path):
    path = tmp_path / "index"
    index.save(path)
    loaded = RAGIndex.load(path)
    assert [doc.id for doc in loaded.documents] == [doc.id for doc in index.documents]
    before = [item.document.id for item in index.search("BM25 k1 saturation", top_k=3)]
    after = [item.document.id for item in loaded.search("BM25 k1 saturation", top_k=3)]
    assert before == after


def test_build_rejects_empty_corpus():
    with pytest.raises(ValueError):
        RAGIndex.build([])
